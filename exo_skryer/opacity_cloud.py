"""
opacity_cloud.py
================
"""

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
_LN10 = 2.302585092994046   # exp(_LN10 * x) is faster than 10.0 ** x
_Q_EXT_MAX = 2.0
_LOGNORMAL_N_NODES = 41
_LOGNORMAL_Z_MAX = 5.0


def _safe_div(num: jnp.ndarray, den: jnp.ndarray) -> jnp.ndarray:
    """Elementwise num/den with 0 where den==0; the inner where keeps gradients finite."""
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
    """Cloud opacity for a lognormal size distribution with median radius r_cm.

    ``batch_size`` radius nodes are evaluated at once (default: all of them, one
    vectorised call, no sequential loop; best on GPU, costs 3 x nnodes x nwl floats).
    ``batch_size=1`` keeps the sequential scan, for schemes whose per-radius work is
    itself large (full Mie, ``lxmie``), so their memory is unchanged.

    Transformed trapezoid rule, as in gCMCRT optools (cloud_tables_dist.f90): with
    r(z) = exp(ln r_g + sqrt(2) ln(sig_g) z), the size integral becomes
    (1/sqrt(pi)) * trapz(exp(-z^2) * f(r(z)), z) on uniform z in [-5, 5]. The nodes
    follow the distribution, so any r_g and sig_g are resolved, and sig_g = 1 reduces
    to a single size. The radius dependence is the same in every layer, so the
    integral is done once per wavelength and scaled by the layer cloud mass.

    Parameters
    ----------
    wl : `~jax.numpy.ndarray`, shape (nwl,)
        Wavelength grid in microns.
    q_c : `~jax.numpy.ndarray`, shape (nlay,)
        Cloud mass mixing ratio.
    rho_d : `~jax.numpy.ndarray`
        Cloud bulk density in g cm^-3.
    r_cm : `~jax.numpy.ndarray`
        Median (geometric mean) radius in cm.
    sig_g : `~jax.numpy.ndarray`
        Geometric standard deviation.
    efficiencies : callable
        ``efficiencies(r_cm) -> (Q_ext, Q_sca, g)`` on the wavelength grid.

    Returns
    -------
    k_ext, ssa, g : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Mass extinction in cm^2 g^-1, single-scattering albedo and asymmetry.
    """
    ln_sigma = jnp.log(sig_g)
    z = jnp.linspace(-_LOGNORMAL_Z_MAX, _LOGNORMAL_Z_MAX, _LOGNORMAL_N_NODES)
    r_nodes = jnp.exp(jnp.log(r_cm) + jnp.sqrt(2.0) * ln_sigma * z)
    weights = jnp.exp(-(z**2)) * (z[1] - z[0]) / jnp.sqrt(jnp.pi)
    weights = weights.at[jnp.array([0, -1])].multiply(0.5)

    if batch_size > 1:
        # All radius nodes at once (lax.map in batches of batch_size; = vmap when it covers them all)
        Q_ext_n, Q_sca_n, g_n = jax.lax.map(efficiencies, r_nodes, batch_size=batch_size)   # (nnodes, nwl)
        dA = weights * jnp.pi * r_nodes**2                                                  # (nnodes,) cm^2
        sigma_ext = dA @ Q_ext_n
        sigma_sca = dA @ Q_sca_n
        sigma_sca_g = dA @ (Q_sca_n * g_n)
    else:
        def _accum(carry, r_w):
            sigma_ext, sigma_sca, sigma_sca_g = carry
            r_i, w_i = r_w
            Q_ext_i, Q_sca_i, g_i = efficiencies(r_i)
            dA = w_i * jnp.pi * r_i**2  # cm^2
            return (sigma_ext + dA * Q_ext_i, sigma_sca + dA * Q_sca_i, sigma_sca_g + dA * Q_sca_i * g_i), None

        zeros = jnp.zeros_like(wl)
        (sigma_ext, sigma_sca, sigma_sca_g), _ = jax.lax.scan(_accum, (zeros, zeros, zeros), (r_nodes, weights))

    # Particles per gram of atmosphere implied by q_c for a lognormal distribution.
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
    """Second-stage landing function for (Q_ext, Q_sca, g).

    Parameters
    ----------
    wl : `~jax.numpy.ndarray`, shape (nwl,)
        Wavelength grid in microns.
    r_cm : `~jax.numpy.ndarray`, shape (nr,) or scalar
        Particle radius in cm.
    params : dict[str, `~jax.numpy.ndarray`]
        Parameters needed by the selected scheme.
    n, k : `~jax.numpy.ndarray`, optional
        Refractive-index arrays on the same wl grid (shape (nwl,)). For all nk-based
        schemes, these must be provided (the "physics" pathway uses cached n,k from
        the registry/opac_cache). The node-interpolation pathway is kept only in
        `direct_nk`.
    eff_scheme : str
        Efficiency scheme identifier. Current options:
        - "f18": Fisher & Heng (2018) Qext model (Qsca=0, g=0 for now)
        - "mie_madt": Rayleigh + MADT blend using retrieved n,k nodes
        - "lxmie": full Lorenz-Mie (LX-MIE) using retrieved n,k nodes

    Returns
    -------
    Q_ext, Q_sca, g : arrays
        Efficiencies and asymmetry parameter. Shape is (nr, nwl) if r_cm is a
        vector, else (nwl,) for scalar radius.
    """
    scheme = eff_scheme.lower().strip()

    if scheme in ("f18", "fisher18", "fisher_heng"):
        return F18_cloud(wl, r_cm, params)

    # nk-based schemes: physics pathway only (cached n,k provided by caller).
    if n is None or k is None:
        raise ValueError(
            "compute_cloud_efficiencies: n and k must be provided for nk-based schemes "
            "(use cached n,k from the registry/opac_cache)."
        )
    wl_support_mask = jnp.ones_like(wl, dtype=bool)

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
    """Rayleigh + MADT blend on a (r, wl) grid using broadcasting."""
    r_um = r_cm * 1e4

    if r_um.ndim == 0:
        x = 2.0 * jnp.pi * r_um / wl
    else:
        x = 2.0 * jnp.pi * r_um[:, None] / wl[None, :]

    Q_ext_ray, Q_sca_ray, g_ray = rayleigh(n, k, x)
    Q_ext_madt, Q_sca_madt, g_madt = madt(n, k, x)

    # Smooth blend between Rayleigh (x=1.0) and MADT (x=3.0) using smootherstep
    t = jnp.clip((x - 1.0) / 2.0, 0.0, 1.0)
    w = 6.0 * t**5 - 15.0 * t**4 + 10.0 * t**3
    Q_ext = (1.0 - w) * Q_ext_ray + w * Q_ext_madt
    Q_sca = (1.0 - w) * Q_sca_ray + w * Q_sca_madt
    g = (1.0 - w) * g_ray + w * g_madt

    # Mask out wavelengths outside the nk node span.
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
    """Full Mie efficiencies (LX-MIE) on a (r, wl) grid."""
    r_um = r_cm * 1e4
    ri = (n - 1.0j * k).astype(jnp.complex128)  # lxmie_mod expects n - i k

    def _one_radius(r_um_val: jnp.ndarray):
        x_wl = (2.0 * jnp.pi * r_um_val) / wl

        def _one_wl(x_val, ri_val, in_support):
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
    """Compute extinction and scattering efficiencies using Rayleigh + MADT blend.

    This function computes Q_ext, Q_sca, and g using a smooth blend between
    Rayleigh scattering (small particles) and Modified Anomalous Diffraction
    Theory (MADT, large particles) based on the size parameter x.

    Parameters
    ----------
    wl_val : `~jax.numpy.ndarray`
        Wavelength in microns.
    n_val : `~jax.numpy.ndarray`
        Real part of the refractive index.
    k_val : `~jax.numpy.ndarray`
        Imaginary part of the refractive index.
    r_eff : `~jax.numpy.ndarray`
        Effective particle radius in microns.

    Returns
    -------
    Q_ext : `~jax.numpy.ndarray`
        Extinction efficiency.
    Q_sca : `~jax.numpy.ndarray`
        Scattering efficiency.
    g : `~jax.numpy.ndarray`
        Asymmetry parameter.
    """
    # Compute size parameter
    x = 2.0 * jnp.pi * r_eff / jnp.maximum(wl_val, 1e-12)

    # Compute Rayleigh and MADT efficiencies using modular functions
    Q_ext_ray, Q_sca_ray, g_ray = rayleigh(n_val, k_val, x)
    Q_ext_madt, Q_sca_madt, g_madt = madt(n_val, k_val, x)

    # Smooth blend between Rayleigh (x=1.0) and MADT (x=3.0) using smootherstep
    t = jnp.clip((x - 1.0) / 2.0, 0.0, 1.0)  # Maps x=1→0, x=3→1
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
    """Conditionally compute Mie efficiencies or return zeros.

    This wrapper uses lax.cond to skip expensive Mie calculations for wavelengths
    outside the node support range, improving performance by avoiding unnecessary
    computation.

    Parameters
    ----------
    wl_val : `~jax.numpy.ndarray`
        Wavelength in microns.
    n_val : `~jax.numpy.ndarray`
        Real part of the refractive index.
    k_val : `~jax.numpy.ndarray`
        Imaginary part of the refractive index.
    r_eff : `~jax.numpy.ndarray`
        Effective particle radius in microns.
    is_in_support : `~jax.numpy.ndarray`
        Boolean indicating if wavelength is within node support range.

    Returns
    -------
    Q_ext : `~jax.numpy.ndarray`
        Extinction efficiency (0.0 if outside support).
    Q_sca : `~jax.numpy.ndarray`
        Scattering efficiency (0.0 if outside support).
    g : `~jax.numpy.ndarray`
        Asymmetry parameter (0.0 if outside support).
    """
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
    """Compute Mie/MADT efficiencies with wavelength support masking."""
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
    """Convenience wrapper: compute efficiencies using cached n,k arrays."""
    return compute_cloud_efficiencies(wl, r_cm, {}, eff_scheme=eff_scheme, n=n, k=k)


def compute_cloud_opacity(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
    opacity_scheme: str = "none",
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Main landing function for cloud opacity calculation.

    This function dispatches to specific cloud opacity schemes based on the
    opacity_scheme parameter. It expects the vertical cloud profile (q_c_lay)
    to already be present in the state dictionary (computed by vert_cloud kernels).

    Parameters
    ----------
    state : dict[str, `~jax.numpy.ndarray`]
        Atmospheric state dictionary containing:

        - `wl` : `~jax.numpy.ndarray`, shape (nwl,)
            Wavelength grid in microns.
        - `p_lay` : `~jax.numpy.ndarray`, shape (nlay,)
            Layer pressures in dyne cm⁻².
        - `q_c_lay` : `~jax.numpy.ndarray`, shape (nlay,)
            Cloud mass mixing ratio per layer (from vert_cloud kernel).
        - `nlay` : int
            Number of atmospheric layers.
        - `nwl` : int
            Number of wavelength points.

    params : dict[str, `~jax.numpy.ndarray`]
        Parameter dictionary containing scheme-specific parameters.
        Required parameters depend on the chosen opacity_scheme.

    opacity_scheme : str, optional
        Cloud opacity scheme identifier. Options:

        - `"none"` or `"zero"`: No cloud opacity (default)
        - `"grey_const"`: Wavelength-independent grey opacity in every layer
        - `"grey_profile"`: Wavelength-independent grey opacity masked by q_c_lay
        - `"grey_qc"`: Grey opacity per gram of cloud times q_c_lay (decays with the profile)
        - `"direct_nk"`: Retrieved refractive index with Mie/MADT scattering
        - `"F18"`: Fisher & Heng (2018) empirical model
        - `"madt_rayleigh"`: Mie/MADT blend using cached n,k on master grid
        - `"lxmie"`: Full Lorenz-Mie (LX-MIE) using cached n,k on master grid
        - `"powerlaw"`: Grey + power-law wavelength dependence

    Returns
    -------
    k_cld : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Cloud extinction coefficient in cm² g⁻¹.
    ssa : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Single-scattering albedo (Q_sca / Q_ext).
    g : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Asymmetry parameter for scattering phase function.
    """


    scheme_lower = opacity_scheme.lower().strip()

    # Dispatch to appropriate scheme
    # First check if zero cloud, grey or deck and powerlaw cloud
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
        # Keep this pathway self-contained (legacy-style).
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

    # ------------------------------------------------------------
    # Microphysical clouds: distribution -> efficiencies -> opacity (F18)
    # ------------------------------------------------------------
    wl = state["wl"]               # (nwl,) microns
    rho_a = state["rho_lay"]       # (nlay,) g cm^-3
    q_c = state["q_c_lay"]         # (nlay,) dimensionless
    q_c = jnp.where(q_c > _QC_EPS, q_c, 0.0)
    rho_d = params["cld_rho"]      # g cm^-3

    # Particle size distribution code:
    # 1 = monodisperse, 2 = polydisperse (lognormal)
    cloud_dist_code = jnp.asarray(params.get("cloud_dist", 1), dtype=jnp.int32)

    eff_scheme = "f18"

    # Retrieved / configured radius parameter is in microns.
    r_um = 10.0 ** params["log_10_cld_r"]
    r_cm = r_um * 1e-4

    def _poly_case(_):
        # lax.cond traces both branches; use .get default so monodisperse configs
        # don't require lognormal params to be present.
        sig_g = params.get("cld_sigma", jnp.asarray(1.0))
        return _lognormal_cloud(
            wl, q_c, rho_d, r_cm, sig_g,
            lambda r: compute_cloud_efficiencies(wl, r, params, eff_scheme=eff_scheme),
        )

    def _mono_case(_):
        # Monodisperse: N0 comes from condensate mass per volume with radius r_cm.
        N0 = (3.0 * rho_a * q_c) / (4.0 * jnp.pi * rho_d * r_cm**3)  # (nlay,) cm^-3
        Q_ext_wl, Q_sca_wl, g_wl = compute_cloud_efficiencies(wl, r_cm, params, eff_scheme=eff_scheme)  # (nwl,)

        alpha_ext = N0[:, None] * Q_ext_wl[None, :] * (jnp.pi * r_cm**2)  # (nlay, nwl) cm^-1
        alpha_sca = N0[:, None] * Q_sca_wl[None, :] * (jnp.pi * r_cm**2)  # (nlay, nwl) cm^-1
        k_ext = alpha_ext / rho_a[:, None]
        k_sca = alpha_sca / rho_a[:, None]
        ssa = _safe_div(k_sca, k_ext)
        g = g_wl[None, :] + jnp.zeros_like(rho_a[:, None])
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
    """Cloud opacity from cached n,k + size distribution integration."""
    wl = state["wl"]               # (nwl,) microns
    rho_a = state["rho_lay"]       # (nlay,) g cm^-3
    q_c = state["q_c_lay"]         # (nlay,) dimensionless
    q_c = jnp.where(q_c > _QC_EPS, q_c, 0.0)
    rho_d = params["cld_rho"]      # g cm^-3

    n = state["cloud_nk_n"]        # (nwl,)
    k = state["cloud_nk_k"]        # (nwl,)

    cloud_dist_code = jnp.asarray(params.get("cloud_dist", 1), dtype=jnp.int32)

    r_um = 10.0 ** params["log_10_cld_r"]
    r_cm = r_um * 1e-4

    has_cloud_any = jnp.any(q_c > 0)

    def _mono_case(_):
        N0 = (3.0 * rho_a * q_c) / (4.0 * jnp.pi * rho_d * r_cm**3)  # (nlay,) cm^-3
        Q_ext_wl, Q_sca_wl, g_wl = compute_cloud_efficiencies(wl, r_cm, params, eff_scheme=eff_scheme, n=n, k=k)
        alpha_ext = N0[:, None] * Q_ext_wl[None, :] * (jnp.pi * r_cm**2)
        alpha_sca = N0[:, None] * Q_sca_wl[None, :] * (jnp.pi * r_cm**2)
        k_ext = alpha_ext / rho_a[:, None]
        k_sca = alpha_sca / rho_a[:, None]
        ssa = _safe_div(k_sca, k_ext)
        g = g_wl[None, :] + jnp.zeros_like(rho_a[:, None])
        q_mask = (q_c > 0)[:, None]
        k_ext = jnp.where(q_mask, k_ext, 0.0)
        ssa = jnp.where(q_mask, ssa, 0.0)
        g = jnp.where(q_mask, g, 0.0)
        return k_ext, ssa, g

    def _poly_case(_):
        sig_g = params.get("cld_sigma", jnp.asarray(1.0))
        # Full Mie allocates (orders x nwl) per radius, so keep its radii sequential.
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

    return jax.lax.cond(has_cloud_any, _do_cloud, _skip_cloud, operand=None)


def _bracket(axis: jnp.ndarray, x: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
    """Left index and linear weight of x on an increasing axis, clamped to its ends."""
    i = jnp.clip(jnp.searchsorted(axis, x, side="right", method="compare_all") - 1, 0, axis.shape[0] - 2)
    w = jnp.clip((x - axis[i]) / (axis[i + 1] - axis[i]), 0.0, 1.0)
    return i, w


def _cloud_log10_r_g(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
    sig: jnp.ndarray,
) -> jnp.ndarray:
    """log10 median radius r_g [um] for the optics-grid lookup: scalar, or (nlay,) with ``cld_r_gamma``.

    The radius is given either as the median radius (``log_10_cld_r``) or as the
    effective radius <r^3>/<r^2> (``log_10_cld_r_eff``), converted with
    r_g = r_eff * exp(-2.5 ln^2 sigma_g) for a log-normal distribution.

    With ``cld_r_gamma`` the radius follows the condensate profile of the vert_cloud scheme:
    r = r_base * (q_c / q_c,base)**gamma with q_c,base = 10**log_10_q_c, above and below the base.
    gamma = 0: constant radius; gamma = 1/3: constant number of particles per gas mass (mass per particle
    proportional to q_c).
    """
    if "cld_r_alpha" in params:
        raise KeyError("cld_r_alpha (radius vs pressure) was removed; use cld_r_gamma (radius vs q_c) instead.")

    if "log_10_cld_r_eff" in params:
        log_r = jnp.asarray(params["log_10_cld_r_eff"])
        is_r_eff = True
    else:
        log_r = jnp.asarray(params["log_10_cld_r"])
        is_r_eff = False

    if "cld_r_gamma" in params:
        if "log_10_q_c" not in params:
            raise KeyError("cld_r_gamma (radius vs q_c) needs log_10_q_c, the condensate mixing ratio at the base.")
        lq = jnp.log10(jnp.maximum(state["q_c_lay"], 1e-300)) - params["log_10_q_c"]
        log_r = log_r + params["cld_r_gamma"] * lq                                       # (nlay,)

    if is_r_eff:
        log_r = log_r - 2.5 * jnp.log(sig) ** 2 / jnp.log(10.0)
    return log_r


def optics_grid_cloud(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Cloud opacity from a precomputed, size-distribution-averaged optics grid.

    Reads the table loaded by ``registry_cloud.load_cloud_optics_grid`` (an LX-MIE
    HDF5 grid over median radius r_g, lognormal width sigma_g and wavelength,
    given in ``cfg.opac.cloud`` as a ``.h5`` path). Per call:

    1. Interpolation in log10 r_g, then sigma_g, on the coarse table, once (constant
       radius) or once per layer (radius gradient); the cost does not depend on the
       model wavelength grid.
    2. Interpolation in log wavelength onto the model grid (indices and weights
       precomputed at load time).
    3. Scale by the cloud mass per layer: k_ext = q_c * (C_ext/<V>) / rho_d.

    ``opac.cloud_interp``: "pchip" (default) monotone piecewise-cubic Hermite on every axis
    (SciPy ``PchipInterpolator`` slopes; C1, no overshoot; the same order and result as the
    ``cloud_quad: grid`` forward-profile path in :mod:`exo_skryer.profile_io`), or "linear"
    (bilinear in (log10 r_g, sigma_g), linear in log wavelength).
    C_ext/<V> and C_sca/<V> are interpolated in log10, g directly. Radii and sigma_g outside
    the table are clamped to its edges (zero gradient there).

    Parameters
    ----------
    state : dict[str, `~jax.numpy.ndarray`]
        Needs ``q_c_lay`` (nlay,) cloud mass mixing ratio from the ``vert_cloud``
        kernel, ``p_lay``, and the ``cloud_optics_*`` cache arrays.
    params : dict[str, `~jax.numpy.ndarray`]
        - ``log_10_cld_r_eff`` : log10 effective radius <r^3>/<r^2> [um], or
          ``log_10_cld_r`` : log10 median radius r_g [um]
        - ``cld_rho`` : condensate bulk density [g cm^-3]
        - ``cld_sigma`` : geometric standard deviation; used when
          ``physics.cloud_dist: log_normal``, otherwise sigma_g = 1 (single size)
        - ``cld_r_gamma`` (optional) : radius power-law index with condensate,
          r = r_base (q_c / q_c,base)**gamma; needs ``log_10_q_c``

    Returns
    -------
    k_ext, ssa, g : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Mass extinction in cm^2 per g of atmosphere, single-scattering albedo
        and asymmetry parameter (zero in cloud-free layers).
    """
    q_c = state["q_c_lay"]
    q_c = jnp.where(q_c > _QC_EPS, q_c, 0.0)
    table = state["cloud_optics_table"]          # (3, nr, ns, nwl_tab)

    lognormal = jnp.asarray(params.get("cloud_dist", 1)) == 2
    sig = jnp.where(lognormal, jnp.asarray(params.get("cld_sigma", 1.0), dtype=table.dtype), 1.0)
    log_r = _cloud_log10_r_g(state, params, sig).astype(table.dtype)   # () or (nlay,)
    lr_grid = state["cloud_optics_log10_r_g"]
    log_r = jnp.clip(log_r, lr_grid[0], lr_grid[-1])                   # radius profiles can leave the grid

    scheme = cloud_interp_scheme(state)
    idx = state["cloud_optics_wl_idx"]
    low = opac_dtype(state) == jnp.float32
    if scheme == "linear":
        ir, wr = _bracket(state["cloud_optics_log10_r_g"], log_r)
        js, ws = _bracket(state["cloud_optics_sigma_g"], sig)
        wr = wr[..., None]
        # Gathers give (3, nwl_tab) for a scalar radius, (3, nlay, nwl_tab) per layer.
        tab = ((1.0 - wr) * ((1.0 - ws) * table[:, ir, js] + ws * table[:, ir, js + 1])
               + wr * ((1.0 - ws) * table[:, ir + 1, js] + ws * table[:, ir + 1, js + 1]))
        # Materialise the coarse (3, [nlay,] nwl_tab) interpolation once: otherwise XLA fuses it into the
        # wavelength gather and redoes the 4-corner (r_g, sigma_g) lookup for every model wavelength.
        tab = jax.lax.optimization_barrier(tab)
        w = state["cloud_optics_wl_w"]
        if low:
            # float32 RT: wavelength interpolation and exp in float32.
            tab, w = tab.astype(jnp.float32), w.astype(jnp.float32)
        vals = (1.0 - w) * tab[..., idx] + w * tab[..., idx + 1]      # (3, nwl) or (3, nlay, nwl)
    else:
        # PCHIP along log10 r_g (4 nodes per layer) for each of the 4 sigma_g nodes around sigma_g,
        # then along sigma_g: (nr, ns, 3, nwl_tab) gathers give ([nlay,] 3, nwl_tab).
        t_rs = jnp.moveaxis(table, 0, 2)
        lr_ax, s_ax = state["cloud_optics_log10_r_g"], state["cloud_optics_sigma_g"]
        tab = interp_table_axis(
            sig, s_ax, lambda j: interp_table_axis(log_r, lr_ax, lambda i: t_rs[i, j], "pchip"), "pchip")
        tab = jnp.moveaxis(tab, -2, 0)                                # (3, [nlay,] nwl_tab)
        # PCHIP in log wavelength: node slopes on the coarse table, then the cubic Hermite form with
        # the basis weights precomputed at load time (4 gathers per model wavelength).
        slope = pchip_node_slopes(state["cloud_optics_log10_wl"].astype(tab.dtype), tab)
        tab, slope = jax.lax.optimization_barrier((tab, slope))
        W = state["cloud_optics_wl_herm"]
        if low:
            tab, slope, W = tab.astype(jnp.float32), slope.astype(jnp.float32), W.astype(jnp.float32)
        vals = W[0] * tab[..., idx] + W[1] * tab[..., idx + 1] + W[2] * slope[..., idx] + W[3] * slope[..., idx + 1]

    # exp(ln10 x) rather than 10 ** x: several times faster on these arrays.
    ext_per_mass = jnp.exp(_LN10 * vals[0]) / jnp.asarray(params["cld_rho"], vals.dtype)   # cm^2 per g condensate
    ssa_wl = jnp.clip(jnp.exp(_LN10 * (vals[1] - vals[0])), 0.0, 1.0)
    g_wl = vals[2]

    has_cloud = (q_c > 0.0)[:, None]
    k_ext = q_c[:, None].astype(vals.dtype) * ext_per_mass
    ssa = jnp.where(has_cloud, ssa_wl, 0.0)
    g = jnp.where(has_cloud, g_wl, 0.0)
    return k_ext, ssa, g


def zero_cloud_opacity(state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Return zero-valued cloud optical properties.

    Parameters
    ----------
    state : dict[str, `~jax.numpy.ndarray`]
        State dictionary containing:

        - `nlay` : int
            Number of atmospheric layers.
        - `nwl` : int
            Number of wavelength points.

    params : dict[str, `~jax.numpy.ndarray`]
        Parameter dictionary (unused; kept for API compatibility).

    Returns
    -------
    k_cld : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Cloud extinction coefficient in cm² g⁻¹ (all zeros).
    ssa : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Single-scattering albedo (all zeros).
    g : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Asymmetry parameter (all zeros).
    """
    del params
    # Use shape directly without int() conversion for JIT compatibility
    shape = (state["nlay"], state["nwl"])
    k_cld = jnp.zeros(shape)
    ssa = jnp.zeros(shape)
    g = jnp.zeros(shape)
    return k_cld, ssa, g


def grey_const_cloud(state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute a globally constant grey cloud opacity.

    Parameters
    ----------
    state : dict[str, `~jax.numpy.ndarray`]
        State dictionary containing scalar entries `nlay` and `nwl`.
    params : dict[str, `~jax.numpy.ndarray`]
        Parameter dictionary containing:

        - `log_10_k_cld_grey` : float
            Log₁₀ of the grey cloud extinction coefficient in cm² g⁻¹.

    Returns
    -------
    k_cld : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Grey cloud extinction coefficient in cm² g⁻¹ in every layer.
    ssa : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Single-scattering albedo (zeros; pure absorption).
    g : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Asymmetry parameter (zeros).
    """
    # Use shape directly without int() conversion for JIT compatibility
    shape = (state["nlay"], state["nwl"])
    opacity_value = 10.0**params["log_10_k_cld_grey"]
    k_cld = jnp.full(shape, opacity_value)
    ssa = jnp.zeros(shape)
    g = jnp.zeros(shape)
    return k_cld, ssa, g


def grey_profile_cloud(state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Grey cloud: constant mass opacity, ssa and g inside the vertical cloud profile.

    Parameters
    ----------
    state : dict[str, `~jax.numpy.ndarray`]
        Atmospheric state dictionary containing:

        - ``nlay`` : int
            Number of atmospheric layers.
        - ``nwl`` : int
            Number of wavelength points.
        - ``cloud_cover_lay`` : `~jax.numpy.ndarray`, shape (nlay,)
            Fraction of each layer inside the cloud from the ``vert_cloud``
            kernel (fractional at the cloud edges, so they move smoothly).
            Kernels without a cover fall back to ``q_c_lay > 0``.

    params : dict[str, `~jax.numpy.ndarray`]
        Parameter dictionary containing:

        - ``log_10_k_cld_grey`` : float
            Log10 grey cloud extinction coefficient in cm² per g of atmosphere.
        - ``cld_ssa`` : float, optional
            Single-scattering albedo, constant with wavelength (default 0:
            pure absorption).
        - ``cld_g`` : float, optional
            Asymmetry parameter, constant with wavelength (default 0).

    Returns
    -------
    k_cld : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Grey cloud extinction coefficient in cm² g⁻¹: ``10**log_10_k_cld_grey``
        times the fraction of the layer inside the cloud.
    ssa : `~jax.numpy.ndarray`, shape (nlay, nwl)
        ``cld_ssa`` inside the cloud, 0 outside.
    g : `~jax.numpy.ndarray`, shape (nlay, nwl)
        ``cld_g`` inside the cloud, 0 outside.
    """
    shape = (state["nlay"], state["nwl"])
    opacity_value = 10.0**params["log_10_k_cld_grey"]
    cover = state.get("cloud_cover_lay")
    if cover is None:
        cover = (state["q_c_lay"] > 0.0).astype(jnp.float64)

    k_cld = cover[:, None] * opacity_value + jnp.zeros(shape)
    inside = (cover > 0.0)[:, None]
    ssa = jnp.where(inside, params.get("cld_ssa", 0.0), 0.0) + jnp.zeros(shape)
    g = jnp.where(inside, params.get("cld_g", 0.0), 0.0) + jnp.zeros(shape)
    return k_cld, ssa, g


def grey_qc_cloud(state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Grey cloud whose opacity follows the cloud mass fraction profile.

    ``k_cld(P) = 10**log_10_k_cld_grey * q_c_lay(P)``: a wavelength-independent
    opacity per gram of cloud times the cloud mass fraction from ``vert_cloud``.
    With ``vert_cloud: f_sed`` this is a grey cloud whose opacity decays above the
    base, ``kappa * q_c * (P / P_base)^f_sed`` (zero below P_base), so f_sed sets
    how fast the cloud thins with altitude. ``kappa`` and ``q_c`` are degenerate
    (only their product enters); fix one of them. Unlike ``grey_profile`` (constant
    opacity wherever the cloud is present), the profile shape matters here.

    Parameters
    ----------
    state : dict[str, `~jax.numpy.ndarray`]
        State dictionary containing ``nlay``, ``nwl`` and ``q_c_lay`` (nlay,),
        the cloud mass fraction from the ``vert_cloud`` kernel.
    params : dict[str, `~jax.numpy.ndarray`]
        Parameter dictionary containing:

        - ``log_10_k_cld_grey`` : float
            Log10 grey cloud opacity in cm² per g of cloud.
        - ``cld_ssa`` : float, optional
            Single-scattering albedo, constant with wavelength (default 0).
        - ``cld_g`` : float, optional
            Asymmetry parameter, constant with wavelength (default 0).

    Returns
    -------
    k_cld : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Cloud extinction coefficient in cm² per g of atmosphere.
    ssa : `~jax.numpy.ndarray`, shape (nlay, nwl)
        ``cld_ssa`` where ``q_c_lay > 0``, 0 elsewhere.
    g : `~jax.numpy.ndarray`, shape (nlay, nwl)
        ``cld_g`` where ``q_c_lay > 0``, 0 elsewhere.
    """
    shape = (state["nlay"], state["nwl"])
    q_c_lay = state["q_c_lay"]
    k_cld = (10.0 ** params["log_10_k_cld_grey"]) * q_c_lay[:, None] + jnp.zeros(shape)
    inside = (q_c_lay > 0.0)[:, None]
    ssa = jnp.where(inside, params.get("cld_ssa", 0.0), 0.0) + jnp.zeros(shape)
    g = jnp.where(inside, params.get("cld_g", 0.0), 0.0) + jnp.zeros(shape)
    return k_cld, ssa, g


def deck_and_powerlaw(state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:

    wl = state["wl"]
    nlay = state["nlay"]

    # Constant grey opacity component
    k_grey = 10.0**params["log_10_k_cld_grey"]

    # Power-law amplitude at reference wavelength
    k_powerlaw = 10.0**params["log_10_k_cld_Ray"]

    # Power-law exponent (alpha=4 gives Rayleigh slope)
    alpha = params["alpha_cld"]

    # Reference wavelength
    wl_ref = params["wl_ref_cld"]

    # Two-component opacity: grey + power-law
    # k(λ) = k_grey + k_powerlaw * (λ/λ_ref)^(-alpha)
    k_wl = k_grey + k_powerlaw * (wl / wl_ref)**(-alpha)

    # Broadcast to (nlay, nwl) using implicit broadcasting
    k_cld = jnp.zeros((nlay, 1)) + k_wl[None, :]

    # Pure absorption (no scattering)
    ssa = jnp.zeros_like(k_cld)
    g = jnp.zeros_like(k_cld)

    return k_cld, ssa, g


# POSEIDON deck / haze (MacDonald & Madhusudhan 2017; POSEIDON absorption.extinction)
POSEIDON_SIGMA_0 = 5.31e-27     # H2 Rayleigh cross section at 0.35 um [cm^2] (POSEIDON: 5.31e-31 m^2)
POSEIDON_WL_0 = 0.35            # haze reference wavelength [um]
DECK_TAU_LAYER = 1.0e10         # optical depth of each deck layer (POSEIDON: kappa = 1e250 m^-1)


def _poseidon_haze_deck(state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray],
                        haze: bool, deck: bool) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """POSEIDON's ``haze`` / ``deck`` / ``deck_haze`` cloud models as a mass opacity [cm^2 g^-1].

    Haze (every layer): kappa = n a sigma_0 (lambda / 0.35 um)^gamma, with n the total number
    density, a = 10**log_10_a_haze, gamma = gamma_haze (-4 is Rayleigh-like) and sigma_0 the H2
    Rayleigh cross section at 0.35 um. The mass opacity is kappa / rho, so k rho dz is POSEIDON's
    kappa dz exactly.

    Deck: opaque in every layer with P_lay > P_deck = 10**log_10_p_deck bar (POSEIDON's layer-centre
    switch, no partial layers). POSEIDON uses kappa = 1e250 m^-1; here each deck layer gets optical
    depth DECK_TAU_LAYER (finite, so the float32 slant-tau contraction stays free of inf * 0). Any ray
    through a deck layer is fully absorbed either way.

    Pure extinction (ssa = g = 0), as POSEIDON's transmission treats it.
    """
    wl = state["wl"]
    rho = state["rho_lay"]
    k = jnp.zeros((state["nlay"], wl.shape[0]), dtype=rho.dtype)
    if haze:
        a = 10.0 ** params["log_10_a_haze"]
        slope = (wl / POSEIDON_WL_0) ** params["gamma_haze"]
        k = k + (state["nd_lay"] * a * POSEIDON_SIGMA_0 / rho)[:, None] * slope[None, :]
    if deck:
        in_deck = state["p_lay"] > 10.0 ** params["log_10_p_deck"] * bar
        k_deck = jnp.where(in_deck, DECK_TAU_LAYER / (rho * state["dz"]), 0.0)
        k = k + k_deck[:, None]
    zeros = jnp.zeros_like(k)
    return k, zeros, zeros


PRT_WL_0 = 0.35  # petitRADTRANS power-law reference wavelength [um]


def prt_deck_powerlaw(state: Dict[str, jnp.ndarray], params: Dict[str, jnp.ndarray]) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """petitRADTRANS opaque cloud deck plus power-law scattering opacity [cm^2 g^-1].

    As in petitRADTRANS (``Pcloud`` + ``kappa_zero`` / ``gamma``; e.g. Maguire et al. 2026,
    HD 209458b 1D JWST + HST retrieval, their Eq. 5):

    - Power law (every layer): kappa = kappa_0 (lambda / 0.35 um)^gamma in cm^2 per g of
      atmosphere, kappa_0 = 10**log_10_kappa_0 (the opacity at 0.35 um), gamma = gamma_scat
      (-4 is Rayleigh-like).
    - Deck: opaque in every layer with P_lay > P_cloud = 10**log_10_p_cloud bar (layer-centre
      switch, as petitRADTRANS). Each deck layer gets optical depth DECK_TAU_LAYER (finite, so the
      float32 slant-tau contraction stays free of inf * 0); any ray through it is absorbed.

    Pure extinction (ssa = g = 0): petitRADTRANS adds the power law to the scattering cross
    section, which transmission treats as extinction. Both parts are cloud opacity, so with
    ``f_cloud`` the clear column has neither (a patchy cloud fraction, the paper's phi).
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
    """POSEIDON ``deck_haze``: params log_10_a_haze, gamma_haze, log_10_p_deck [log10 bar]."""
    return _poseidon_haze_deck(state, params, haze=True, deck=True)


def poseidon_haze(state, params):
    """POSEIDON ``haze``: params log_10_a_haze, gamma_haze."""
    return _poseidon_haze_deck(state, params, haze=True, deck=False)


def poseidon_deck(state, params):
    """POSEIDON ``deck``: param log_10_p_deck [log10 bar]."""
    return _poseidon_haze_deck(state, params, haze=False, deck=True)


def F18_cloud(
    wl: jnp.ndarray,
    r_cm: jnp.ndarray,
    params: Dict[str, jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Fisher & Heng (2018) extinction-efficiency model (optics only).

    This is an "optics engine" that returns (Q_ext, Q_sca, g). For now it
    assumes pure absorption (Q_sca = 0, g = 0).

    Parameters
    ----------
    wl : `~jax.numpy.ndarray`, shape (nwl,)
        Wavelength grid in microns.
    r_cm : `~jax.numpy.ndarray`, shape (nr,) or scalar
        Particle radius in cm.
    params : dict[str, `~jax.numpy.ndarray`]
        Parameter dictionary containing:
        - `cld_Q0`, `cld_Q1`, `cld_a`, `cld_sigma` (sigma currently unused here)

    Returns
    -------
    Q_ext : `~jax.numpy.ndarray`, shape (nr, nwl) or (nwl,) if r_cm is scalar
        Extinction efficiency.
    Q_sca : `~jax.numpy.ndarray`, same shape as Q_ext
        Scattering efficiency (zeros).
    g : `~jax.numpy.ndarray`, same shape as Q_ext
        Asymmetry parameter (zeros).
    """
    Q0 = params["cld_Q0"]
    Q1 = params["cld_Q1"]
    a = params["cld_a"]

    # Convert radius to microns to match wl units for size parameter.
    r_um = r_cm * 1e4

    # Broadcast to (nr, nwl) when r_cm is a vector.
    if r_um.ndim == 0:
        x = (2.0 * jnp.pi * r_um) / jnp.maximum(wl, 1e-30)
    else:
        x = (2.0 * jnp.pi * r_um[:, None]) / jnp.maximum(wl[None, :], 1e-30)

    x = jnp.maximum(x, 1e-30)
    Q_ext = Q1 / (Q0 * x ** (-a) + x**0.2)

    Q_sca = jnp.zeros_like(Q_ext)
    g = jnp.zeros_like(Q_ext)
    return Q_ext, Q_sca, g

def direct_nk(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Compute cloud optical properties from retrieved refractive-index nodes.

    This function retrieves node values describing the complex refractive
    index (n, k) as a function of wavelength, interpolates them onto the model
    wavelength grid, and computes wavelength-dependent optical properties using
    Mie/MADT scattering. The vertical profile is provided via q_c_lay in the
    state dictionary (computed separately by vert_cloud kernels).

    Parameters
    ----------
    state : dict[str, `~jax.numpy.ndarray`]
        Atmospheric state dictionary containing:

        - `wl` : `~jax.numpy.ndarray`, shape (nwl,)
            Wavelength grid in microns.
        - `q_c_lay` : `~jax.numpy.ndarray`, shape (nlay,)
            Cloud mass mixing ratio per layer (from vert_cloud kernel).

    params : dict[str, `~jax.numpy.ndarray`]
        Parameter dictionary containing:

        - `wl_node_0`..`wl_node_12` : float
            Wavelength nodes (microns).
        - `n_0`..`n_12` : float
            Real refractive-index nodes.
        - `log_10_k_0`..`log_10_k_12` : float
            Log₁₀ imaginary refractive-index nodes.
        - `log_10_cld_r` : float
            Log₁₀ particle radius in microns.
        - `cld_rho` : float
            Cloud bulk density in g cm⁻³.

    Returns
    -------
    k_cld : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Cloud extinction coefficient in cm² g⁻¹.
    ssa : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Single-scattering albedo derived from (Q_sca / Q_ext).
    g : `~jax.numpy.ndarray`, shape (nlay, nwl)
        Asymmetry parameter (zeros in this implementation).
    """
    wl = state["wl"]          # (nwl,) in micron
    q_c_lay = state["q_c_lay"]  # (nlay,)
    q_c_lay = jnp.where(q_c_lay > _QC_EPS, q_c_lay, 0.0)
    has_cloud_any = jnp.any(q_c_lay > 0)

    # -----------------------------------------------------------------------
    # Retrieved / configured knobs
    # -----------------------------------------------------------------------
    r_eff = 10.0 ** params["log_10_cld_r"]  # particle radius (um)
    cld_rho = params["cld_rho"]  # Cloud bulk density, defaults to 1.0 g/cm³

    # Keep n positive for scattering math sanity (doesn't forbid n<1)
    n_floor = 1e-6

    # -----------------------------
    # Retrieve k(wl) from log-nodes
    # -----------------------------
    # Use jnp.stack instead of list comprehension for efficiency
    wl_nodes = jnp.stack([params[f"wl_node_{i}"] for i in range(13)])
    # Limit nk contribution to the wavelength span covered by the nodes
    wl_support_min = jnp.min(wl_nodes)
    wl_support_max = jnp.max(wl_nodes)
    wl_support_mask = jnp.logical_and(wl >= wl_support_min, wl <= wl_support_max)

    # Retrieve n(wl) / k(wl) node values using jnp.stack
    n_nodes = jnp.stack([params[f"n_{i}"] for i in range(13)])
    log10_k_nodes = jnp.stack([params[f"log_10_k_{i}"] for i in range(13)])

    n_interp = pchip_1d(wl, wl_nodes, n_nodes)
    log10_k_interp = pchip_1d(wl, wl_nodes, log10_k_nodes)
    n = jnp.maximum(n_interp, n_floor)
    k = jnp.maximum(10.0 ** log10_k_interp, 1e-12)
    n = jnp.where(wl_support_mask, n, n_floor)
    k = jnp.where(wl_support_mask, k, 1e-12)

    def _do_cloud(_):
        # Compute Mie/MADT efficiencies conditionally (skip wavelengths outside node support)
        Q_ext_vals, Q_sca_vals, g_vals = jax.vmap(_compute_mie_or_zero, in_axes=(0, 0, 0, None, 0))(
            wl, n, k, r_eff, wl_support_mask
        )

        # Compute cloud opacity using vertical profile from state
        k_cld = (
            (3.0 * q_c_lay[:, None] * Q_ext_vals[None, :])
            / (4.0 * cld_rho * (r_eff * 1e-4))
        )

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

    return jax.lax.cond(has_cloud_any, _do_cloud, _skip_cloud, operand=None)


def nk_f18_blend(
    state: Dict[str, jnp.ndarray],
    params: Dict[str, jnp.ndarray],
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Additive combination of direct_nk and F18 cloud opacity.

    Both components share the same vertical cloud profile (``q_c_lay`` from
    ``state``).  The ``direct_nk`` component uses the standard node parameters
    (``wl_node_*``, ``n_*``, ``log_10_k_*``, ``log_10_cld_r``, ``cld_rho``).
    The F18 component uses namespaced parameters to avoid collision:
    ``log_10_cld_r_f18``, ``cld_rho_f18``, ``cld_Q0``, ``cld_Q1``, ``cld_a``.

    Extinction is additive.  The combined single-scattering albedo and
    asymmetry parameter are weighted by each component's scattering opacity
    (k_ext × ssa), so the result is physically consistent regardless of the
    relative magnitudes of the two contributions.

    Parameters
    ----------
    state : dict
        Atmospheric state; must contain ``wl``, ``q_c_lay``, ``nlay``, ``nwl``.
    params : dict
        Must contain all ``direct_nk`` params plus the F18-namespaced params
        listed above.

    Returns
    -------
    k_cld : jnp.ndarray, shape (nlay, nwl)
        Combined cloud extinction coefficient in cm² g⁻¹.
    ssa : jnp.ndarray, shape (nlay, nwl)
        Combined single-scattering albedo.
    g : jnp.ndarray, shape (nlay, nwl)
        Combined asymmetry parameter (flux-weighted over scattering opacities).
    """
    # --- direct_nk component ---
    k_nk, ssa_nk, g_nk = direct_nk(state, params)

    # --- F18 component ---
    wl = state["wl"]
    q_c_lay = state["q_c_lay"]
    q_c_lay = jnp.where(q_c_lay > _QC_EPS, q_c_lay, 0.0)

    r_um_f18 = 10.0 ** params["log_10_cld_r_f18"]
    r_cm_f18 = r_um_f18 * 1e-4
    cld_rho_f18 = params["cld_rho_f18"]

    Q_ext_f18, Q_sca_f18, g_eff_f18 = F18_cloud(wl, r_cm_f18, params)

    # Convert efficiencies to mass extinction coefficient (cm² g⁻¹):
    #   k = (3 q_c Q_ext) / (4 rho r)
    k_f18_wl = (3.0 * Q_ext_f18) / (4.0 * cld_rho_f18 * r_cm_f18)  # (nwl,)
    k_f18 = q_c_lay[:, None] * k_f18_wl[None, :]                     # (nlay, nwl)

    ssa_f18_wl = jnp.clip(
        Q_sca_f18 / jnp.maximum(Q_ext_f18, _DIV_EPS), 0.0, 1.0
    )
    ssa_f18 = ssa_f18_wl[None, :] + jnp.zeros_like(k_f18)
    g_f18 = g_eff_f18[None, :] + jnp.zeros_like(k_f18)

    # Zero out layers with no cloud mass
    q_mask = (q_c_lay > 0)[:, None]
    k_f18 = jnp.where(q_mask, k_f18, 0.0)
    ssa_f18 = jnp.where(q_mask, ssa_f18, 0.0)
    g_f18 = jnp.where(q_mask, g_f18, 0.0)

    # --- Additive combination ---
    k_total = k_nk + k_f18

    # Flux-weighted ssa and g: conserve scattered power and phase function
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
    """F18 continuum plus a skew-normal spectral feature with a Rayleigh size window.

    The extinction efficiency is

        Q_ext(λ) = clip(Q_cont(λ) + W(x) · Q_feat(λ), 0, _Q_EXT_MAX)

    where the continuum follows Fisher & Heng (2018),

        Q_cont = Q1 / (Q0 · x^{-a} + x^{0.2}),   x = 2π r / λ,

    the spectral feature is a skew-normal profile in wavelength,

        Q_feat = 2 A exp(-z²/2) Φ(ξ z),   z = (λ - λ0) / ω,

    with Φ the standard normal CDF, and the size-parameter window

        W(x) = exp(-x / x0)

    suppresses the feature for large particles (geometric-optics regime),
    consistent with the Rayleigh origin of the absorption feature.
    Pure absorption is assumed (Q_sca = 0, g = 0).

    Parameters
    ----------
    state : dict
        Must contain ``wl`` (μm), ``q_c_lay``, ``nlay``, ``nwl``.
    params : dict
        ``log_10_cld_r``   — log₁₀ particle radius (μm)
        ``cld_rho``        — bulk density (g cm⁻³)
        ``cld_Q0``         — continuum opacity scale
        ``cld_Q1``         — continuum opacity scale
        ``cld_a``          — continuum power-law index
        ``cld_amp``        — skew-normal feature amplitude A
        ``cld_lam0``       — feature central wavelength λ0 (μm)
        ``cld_omega``      — feature width ω (μm)
        ``cld_xi``         — skewness parameter ξ  (0 → symmetric Gaussian)
        ``cld_x0``         — size-window rolloff scale x0

    Returns
    -------
    k_cld : jnp.ndarray, shape (nlay, nwl)
        Cloud extinction coefficient in cm² g⁻¹.
    ssa : jnp.ndarray, shape (nlay, nwl)
        Single-scattering albedo (zeros — pure absorption).
    g : jnp.ndarray, shape (nlay, nwl)
        Asymmetry parameter (zeros).
    """
    wl = state["wl"]                  # (nwl,) μm
    q_c_lay = state["q_c_lay"]        # (nlay,)
    q_c_lay = jnp.where(q_c_lay > _QC_EPS, q_c_lay, 0.0)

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

    # Size parameter (nwl,)
    x = (2.0 * jnp.pi * r_um) / jnp.maximum(wl, _DIV_EPS)

    # F18 continuum
    Q_cont = Q1 / (Q0 * x ** (-a) + x ** 0.2)

    # Skew-normal feature: 2 A exp(-z^2/2) Phi(xi z)
    z = (wl - lam0) / jnp.maximum(omega, _DIV_EPS)
    Phi_xi_z = 0.5 * (1.0 + jax.scipy.special.erf(xi * z / jnp.sqrt(2.0)))
    Q_feat = 2.0 * amp * jnp.exp(-0.5 * z ** 2) * Phi_xi_z

    # Rayleigh size window: suppresses feature for large particles.
    W = jnp.exp(-x / jnp.maximum(x0, _DIV_EPS))

    # Combined, clipped to guard against unphysical values.
    Q_ext = jnp.clip(Q_cont + W * Q_feat, 0.0, _Q_EXT_MAX)

    k_wl  = (3.0 * Q_ext) / (4.0 * rho * r_cm)         # (nwl,)
    k_cld = q_c_lay[:, None] * k_wl[None, :]            # (nlay, nwl)
    zeros = jnp.zeros_like(k_cld)
    return k_cld, zeros, zeros
