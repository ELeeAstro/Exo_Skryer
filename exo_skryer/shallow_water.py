"""
shallow_water.py
================

Terminator temperature fields T(lat, lon) for multi-D transmission (``physics.T_field``; rt_scheme
``transit_1_5d_map``, ``transit_2d`` or ``transit_3d``). Fields are solved on a (lat, lon) grid and
averaged over the terminator zones of the TRIDENT-style column grid; each column is isothermal at its
zone temperature (``vert_Tp: isothermal``), chemistry and clouds shared.

Coordinates: lon from the substellar point, east > 0 (rotation and jet direction); evening
terminator lon = +90 deg, morning lon = -90 deg. Fields are north-south symmetric.

Shallow water (``T_field: shallow_water``, ``physics.sw_model``), T = T_nightside + dT_eq * h:

- ``ca`` (Cowan & Agol 2011, linear-T): Fourier modes of h_eq = max(cos lat cos lon, 0) scaled by
  1 / (1 + i k eps(lat)), eps = tau_rad / tau_adv on a Gaussian jet of width ``Lam_jet`` [rad].
  Free: ``T_nightside``, ``dT_eq``, ``log_10_eps``; fixed: ``Lam_jet``.
- ``hp`` (Hammond & Pierrehumbert 2018): steady linear shallow water on the equatorial beta plane
  about a geostrophic jet U(y) = U_0 exp(-y^2 / 2 w^2), Newtonian cooling (tau_rad) and Rayleigh drag
  (tau_drag, default tau_rad); finite differences in y (v = 0 at the poles) per zonal wavenumber
  n = 0 .. ``physics.sw_nmax`` (default 6). Units: c, L_eq = sqrt(c / beta), T_s = 1 / sqrt(c beta).
  Free: ``T_nightside``, ``dT_eq``, ``log_10_tau_rad`` [s], ``U_over_c`` = U_0 / c (prior in [0, 1],
  linear regime). Fixed: ``P_rot`` [days]; ``c_wave`` [m s^-1] or ``T_eq`` [K] + ``mu_wave``
  [g mol^-1], c = N H = sqrt(kappa R T_eq / mu), ``kappa_ad`` (default 2/7). Optional: ``Lam_jet``
  [rad] (default L_eq / a, w = 1), ``log_10_tau_drag`` [s]. a = R_p.

Spherical harmonics (``T_field: spherical_harmonic``): north-south symmetric real harmonics to
l = 2 in a terminator-aligned basis (x substellar, y east = evening, z north). The basis
{1, y, z^2 - 1/2, x, x y, x^2} (same span as {1, x, y, x y, x^2 - y^2, 3 z^2 - 1}) leaves only
{1, y, z^2 - 1/2} on the terminator ring (x = 0), all zero-mean except 1:

    T = T_term + (dT_EW / 2) y - dT_pole (z^2 - 1/2) + (dT_DN / 2) x + (dT_DNa / 2) x y + dT_xx x^2

Parameters [K]: ``T_term`` ring-mean terminator T (required); ``dT_EW`` evening - morning (equator);
``dT_pole`` equator - pole (terminator); ``dT_DN`` substellar - antistellar; ``dT_DNa`` east-west
day-night gradient difference; ``dT_xx`` along-ray curvature (missing = 0). Smooth floor
T -> T_floor + s softplus((T - T_floor) / s): ``physics.sh_T_floor`` (default 300 K, ``off``),
``physics.sh_floor_softness`` s (default 20 K). Evaluated exactly at zone sub-samples. Numpy helpers:
``sh_derived``, ``sh_to_ylm``, ``sh_project_map`` (fit any T map, e.g. CA, HP, GCM).

Positive SH dipole (``T_field: sh_positive``, isothermal only): l <= 1 part,
T = T_term + A cos(lat) cos(lon - hotspot_offset),

    A = A_frac (T_term - T_min),    dT_EW = 2 A sin(hotspot_offset),    dT_DN = 2 A cos(hotspot_offset),

so T >= T_min exactly (no floor). ``T_term`` [K], ``A_frac`` U(0, 1), ``hotspot_offset`` [deg,
east > 0], ``T_min`` [K, default 300]. transit_1_5d_map (blind to dT_DN): fix hotspot_offset = 90,
A_frac U(-1, 1).

Zone grid (all fields): ``sw_n_phi``, ``n_slice_dn``, ``sw_beta_dn``, ``sw_n_sub``.

Modes (``physics.T_field_mode``):

- ``isothermal`` (default): each column isothermal at its zone-mean T; shared chemistry and clouds.
- ``two_profile``: h(lat, lon) = field min-max normalised to [0, 1] on the solve grid
  (``h_function``), zone-averaged; each column mixes 1D references ``_day`` (h = 1) and ``_night``
  (h = 0): T(p) linear, log VMR log-linear, other per-column parameters linear
  (``trans_schemes.interp_columns``); shared ones ``_joint``. Amplitudes drop out (``T_nightside``,
  ``dT_eq``; ``T_term``, ``dT_DN``); ``spherical_harmonic`` ``dT_EW``, ``dT_pole``, ``dT_DNa``,
  ``dT_xx`` are ratios to dT_DN = 1 (optional). All shape parameters take ``_joint``
  (e.g. ``log_10_eps_joint``).

Weight maps (``physics.maps``, ``two_profile`` only): smooth w(lat, lon) in [0, 1] per mixed
quantity, zone-averaged (1 = ``_day``, 0 = ``_night``). Keys: ``T``, a species (e.g. ``H2O``), a
per-column parameter base name (e.g. ``log_10_p_top_slab``), ``cloud`` (cloud opacity x w; 0 = clear)
and ``default`` (everything else; default ``h``). Specs (``parse_map``):

- ``h``: the T_field shape; a number in [0, 1]: constant.
- ``{type: step, of: <map>, threshold: <name>, width: 0.05, side: below}``:
  sigmoid((threshold - m) / width) (``side: above`` flips); threshold a ``_joint`` parameter (named
  without ``_joint``) or a number.
- ``{type: field, model: ca | hp | sh, prefix: <p>}``: independent normalised shape with ``_joint``
  parameters ``<p><name>`` (falls back to unprefixed).
- ``{type: one_minus, of: <map>}``: 1 - m.

Steps and fields are evaluated at zone sub-samples before averaging (smooth in the parameters).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Dict, Optional, Tuple

import jax
import jax.numpy as jnp

from .data_constants import R_jup

__all__ = [
    "SW_MODELS",
    "SWSettings",
    "sw_settings",
    "make_grid",
    "field_CA",
    "field_HP",
    "sample_field",
    "terminator_to_latlon",
    "zone_temperatures",
    "zone_theta_edges",
    "sw_field",
    "required_params",
    "missing_params",
    "wave_speed",
    "SH_PARAMS",
    "sh_positive_params",
    "sh_basis",
    "sh_coeffs",
    "T_sh",
    "sh_derived",
    "sh_to_ylm",
    "sh_project_map",
    "field_function",
    "h_function",
    "shape_params",
    "TF_MODES",
    "MapSpec",
    "parse_map",
    "parse_maps",
    "map_requirements",
    "map_function",
    "zone_maps",
]

SW_MODELS = ("ca", "hp")
SW_ANCHORS = ("nightside", "terminator", "irradiation")
# sw_anchor amplitude parameters (replace T_nightside, dT_eq)
ANCHOR_PARAMS = {"nightside": ("T_nightside", "dT_eq"), "terminator": ("T_term", "dT_eq"),
                 "irradiation": ("T_eq_irr", "C_sw")}   # + optional A_B (default 0)
YLM_MODEL = "ylm"
# kelp (Morris et al.) / Heng & Workman (2014) h_11 map: T = T_eq_irr (1 - A_B)^(1/4) (1 + h_11)
# T_eq_irr = f T_s sqrt(R_s / a); shape: C_11, hotspot_offset [deg, east > 0], alpha_fluid, omega_drag
# Equator: h_11 = A cos(lon - offset), A = 2 a w C_11 / (w^2 a^4 + 1)
KELP_MODEL = "kelp"
KELP_PARAMS = ("T_eq_irr", "C_11", "hotspot_offset")
KELP_OPTIONAL = {"A_B": 0.0, "alpha_fluid": 0.6, "omega_drag": 4.5}
# Positive SH dipole: T = T_term + A cos(lat) cos(lon - hotspot_offset), A = A_frac (T_term - T_min)
SHPOS_MODEL = "sh_positive"
SHPOS_PARAMS = ("T_term", "A_frac", "hotspot_offset")
SHPOS_OPTIONAL = {"T_min": 300.0}
TF_MODES = ("isothermal", "two_profile")
# Isothermal mode: field sets T_iso (isothermal / constant) or T_strat (strat_rcb, deep adiabat shared)
TF_TARGETS = ("T_iso", "T_strat")
TF_CLOUDS = ("none", "cold")
SH_PARAMS = ("T_term", "dT_EW", "dT_pole", "dT_DN", "dT_DNa", "dT_xx")
_DAY = 86400.0
R_gas_SI = 8.31446261815324                 # J mol^-1 K^-1


@dataclass(frozen=True)
class SWSettings:
    """Static temperature-field settings (``physics`` keys in brackets).

    model [sw_model]: ``ca``, ``hp``, or ``ylm`` (spherical_harmonic; ``T_floor`` [sh_T_floor,
    None = off], ``floor_softness`` [sh_floor_softness]). ``n_phi`` [sw_n_phi]: equal northern sectors
    over phi in [-pi/2, pi/2], mirrored south, even (default 4 for transit_3d, else 2). Theta
    (transit_2d / transit_3d): day and night slices plus ``n_slice_dn`` [n_slice_dn, 8] equal slices
    across ``beta_deg`` [sw_beta_dn, 80] centred on the terminator; transit_1_5d_map: one full-chord
    slice, field averaged over |theta| <= ``beta_deg`` / 2. ``n_sub`` [sw_n_sub]: sub-samples per zone
    side; solve grid ``nlat`` x ``nlon`` [sw_nlat, sw_nlon]; ``nmax`` [sw_nmax]: ``hp`` wavenumbers (6).
    """
    model: str
    n_phi: int
    n_slice_dn: int
    beta_deg: float
    n_sub: int
    nlat: int
    nlon: int
    nmax: int = 6
    T_floor: Optional[float] = 300.0
    floor_softness: float = 20.0
    mode: str = "isothermal"
    target: str = "T_iso"                  # isothermal mode: per-column vert_Tp parameter
    cloud: str = "none"                    # "cold": cloud where field T < T_c (both modes)
    cloud_width: float = 25.0              # cold-trap step width [K]
    sh_fields: tuple = ()                  # isothermal: ((column param, prefix), ...), physical units
    anchor: str = "nightside"              # ca / hp: "terminator" = T_term + dT_eq (S - <S>_ring)
                                           # "irradiation" = T_eq_irr (1 - A_B)^(1/4) [1 + C_sw (S - <S>_area)]


def sw_settings(cfg, geometry: str) -> Optional[SWSettings]:
    """Temperature-field settings from ``cfg.physics`` (T_field default kelp in multi-D; None in 1d / 1_5d)."""
    phys = cfg.physics
    default = "kelp" if geometry in ("1_5d_map", "3d") else "none"   # multi-D: always a field
    field = str(getattr(phys, "T_field", None) or default).strip().lower()
    if field in ("none", "off"):
        if geometry in ("1_5d_map", "3d"):
            raise ValueError("Multi-D transmission (transit_1_5d_map / 2d / 3d) needs a T_field "
                             "(default kelp); for independent limb columns use transit_1_5d.")
        return None
    if field not in ("shallow_water", "sw", "spherical_harmonic", "ylm", "kelp", "hml", "sh_positive"):
        raise ValueError(f"physics.T_field must be shallow_water, spherical_harmonic, sh_positive, kelp or None, got {field!r}.")
    if geometry not in ("1_5d_map", "3d"):
        raise NotImplementedError(f"physics.T_field: {field} needs rt_scheme transit_1_5d_map (one column per limb), "
                                  "transit_2d (orange slices) or transit_3d.")
    rt = str(getattr(phys, "rt_scheme", "")).strip().lower()
    get = lambda k, d: getattr(phys, k, None) if getattr(phys, k, None) is not None else d
    if field in ("spherical_harmonic", "ylm"):
        model = YLM_MODEL
    elif field in ("kelp", "hml"):
        model = KELP_MODEL
    elif field == "sh_positive":
        model = SHPOS_MODEL
    else:
        model = str(get("sw_model", "ca")).strip().lower()
        if model not in SW_MODELS:
            raise ValueError(f"physics.sw_model must be one of {SW_MODELS}, got {model!r}.")
    if getattr(phys, "sh_log_space", None) is not None:
        raise ValueError("physics.sh_log_space was removed: spherical_harmonic now uses T_term, dT_EW, ... [K].")
    mode = str(get("T_field_mode", "isothermal")).strip().lower()
    if mode not in TF_MODES:
        raise ValueError(f"physics.T_field_mode must be one of {TF_MODES}, got {mode!r}.")
    if model in (KELP_MODEL, SHPOS_MODEL) and mode != "isothermal":
        raise NotImplementedError(f"physics.T_field: {field} is in physical units: use T_field_mode: isothermal.")
    floor = get("sh_T_floor", 300.0)
    floor = None if str(floor).strip().lower() in ("off", "none", "false") else float(floor)
    if model == SHPOS_MODEL:
        floor = None                                    # T >= T_min by construction
    # Defaults: 1.5D map 4 sub-bands over +-20 deg; 2D / 3D 8 x 10 deg over +-40 deg (+ day / night slices)
    # transit_3d: 4 latitude sectors (2 per limb)
    along = geometry == "3d"
    s = SWSettings(model=model, n_phi=int(get("sw_n_phi", 4 if rt == "transit_3d" else 2)),
                   n_slice_dn=int(get("n_slice_dn", 8 if along else 4)), beta_deg=float(get("sw_beta_dn", 80.0 if along else 40.0)),
                   n_sub=int(get("sw_n_sub", 3)), nlat=int(get("sw_nlat", 61)), nlon=int(get("sw_nlon", 64)),
                   nmax=int(get("sw_nmax", 6)), T_floor=floor,
                   floor_softness=float(get("sh_floor_softness", 20.0)), mode=mode,
                   target=str(get("T_field_target", "T_iso")).strip(),
                   cloud=str(get("T_field_cloud", "none")).strip().lower(),
                   cloud_width=float(get("T_field_cloud_width", 25.0)))
    if s.target not in TF_TARGETS:
        raise ValueError(f"physics.T_field_target must be one of {TF_TARGETS}, got {s.target!r}.")
    if s.cloud not in TF_CLOUDS:
        raise ValueError(f"physics.T_field_cloud must be one of {TF_CLOUDS}, got {s.cloud!r}.")
    if s.mode != "isothermal" and s.target != "T_iso":
        raise ValueError("physics.T_field_target is for T_field_mode: isothermal (two_profile mixes "
                         "whole _day / _night reference profiles).")
    if s.cloud_width <= 0.0:
        raise ValueError("physics.T_field_cloud_width must be > 0 K.")
    anchor = str(get("sw_anchor", "nightside")).strip().lower()
    if anchor not in SW_ANCHORS:
        raise ValueError(f"physics.sw_anchor must be one of {SW_ANCHORS}, got {anchor!r}.")
    if anchor != "nightside" and (model not in SW_MODELS or mode != "isothermal"):
        raise ValueError(f"physics.sw_anchor: {anchor} is for T_field: shallow_water (ca / hp) in T_field_mode: isothermal.")
    s = replace(s, anchor=anchor)
    fields = parse_sh_fields(phys)
    s = replace(s, sh_fields=fields)
    if s.n_phi < 1 or s.n_slice_dn < 0 or s.n_sub < 1:
        raise ValueError("physics.sw_n_phi must be >= 1, n_slice_dn >= 0, sw_n_sub >= 1.")
    if s.n_phi % 2:
        raise ValueError(f"{rt} with a T_field needs an even physics.sw_n_phi "
                         "(sector edge at the pole between evening and morning).")
    if rt == "transit_2d" and s.n_phi != 2:
        raise ValueError("transit_2d has one latitude bin per limb (physics.sw_n_phi: 2); latitude bins need "
                         "transit_3d. (In transit_1_5d_map sw_n_phi only sets the latitude averaging of each limb column.)")
    if rt == "transit_3d" and s.n_phi == 2:
        print("[info] transit_3d with sw_n_phi 2 (one latitude bin per limb) = transit_2d (orange slices).")
    if s.floor_softness <= 0.0:
        raise ValueError("physics.sh_floor_softness must be > 0 K.")
    if not 0.0 < s.beta_deg < 180.0:
        raise ValueError("physics.sw_beta_dn must be in (0, 180) degrees.")
    return s


def make_grid(nlat: int = 61, nlon: int = 64):
    """Solve grid: lat (nlat,) incl. poles, lon (nlon,) from -pi, h_eq = max(cos lat cos lon, 0) (nlat, nlon)."""
    lat = jnp.linspace(-0.5 * jnp.pi, 0.5 * jnp.pi, nlat)
    lon = jnp.linspace(-jnp.pi, jnp.pi, nlon, endpoint=False)
    h_eq = jnp.maximum(jnp.cos(lat)[:, None] * jnp.cos(lon)[None, :], 0.0)
    return lat, lon, h_eq


def field_CA(T_night, dT_eq, log10_eps, Lam, grid):
    """Cowan & Agol (2011) linear-T field (nlat, nlon): eps = 10^log10_eps on a Gaussian jet."""
    lat, lon, h_eq = grid
    eps = 10.0 ** log10_eps * jnp.exp(-0.5 * (lat / Lam) ** 2)[:, None]
    k = jnp.fft.fftfreq(lon.size, 1.0 / lon.size)[None, :]
    h = jnp.real(jnp.fft.ifft(jnp.fft.fft(h_eq, axis=1) / (1.0 + 1j * k * eps), axis=1))
    return T_night + dT_eq * h


def field_HP(T_night, dT_eq, log10_tau_rad, U0, a, Omega, c, grid, nmax: int = 6, tau_drag=None,
             Lam_jet=None):
    """Hammond & Pierrehumbert (2018) linear shallow-water field (nlat, nlon).

    U0 = U_jet / c, a [m], Omega [s^-1], c [m s^-1], tau_rad / tau_drag [s], Lam_jet [rad] jet
    half-width in latitude (None: L_eq / a). y = lat / Lam, Lam = L_eq / a; jet U0 exp(-y^2 / 2 w^2),
    w = Lam_jet / Lam; geostrophic height H0 = 1 + U0 w^2 exp(-y^2 / 2 w^2) (dH0/dy = -y U).
    """
    lat, lon, h_eq = grid
    beta = 2.0 * Omega / a
    L_eq = jnp.sqrt(c / beta)
    Lam = L_eq / a
    T_s = 1.0 / jnp.sqrt(c * beta)
    a_r = T_s / 10.0 ** log10_tau_rad
    a_d = a_r if tau_drag is None else T_s / tau_drag
    w2 = 1.0 if Lam_jet is None else (Lam_jet / Lam) ** 2

    y = lat / Lam
    N = y.size
    dy = y[1] - y[0]
    U = U0 * jnp.exp(-0.5 * y ** 2 / w2)
    dU = -y / w2 * U
    H0 = 1.0 + U0 * w2 * jnp.exp(-0.5 * y ** 2 / w2)     # geostrophic: dH/dy = -y U

    D = jnp.diag(jnp.full(N - 1, 0.5 / dy), 1) - jnp.diag(jnp.full(N - 1, 0.5 / dy), -1)
    D = D.at[0, :2].set(jnp.array([-1.0 / dy, 1.0 / dy])).at[-1, -2:].set(jnp.array([-1.0 / dy, 1.0 / dy]))
    I = jnp.eye(N)
    Y = jnp.diag(y)
    Hk = jnp.fft.rfft(h_eq, axis=1)[:, : nmax + 1] / lon.size     # (N, nmax + 1)
    v_rows = jnp.array([N, 2 * N - 1])                              # v = 0 at the poles

    def solve_k(n, Hn):
        k = n * Lam
        ik = 1j * k
        A = jnp.block([
            [jnp.diag(a_d + ik * U), jnp.diag(dU - y).astype(complex), ik * I],
            [Y.astype(complex), jnp.diag(a_d + ik * U), D.astype(complex)],
            [ik * jnp.diag(H0), (jnp.diag(H0) @ D - jnp.diag(y * U)).astype(complex), jnp.diag(a_r + ik * U)],
        ])
        b = jnp.concatenate([jnp.zeros(2 * N, complex), a_r * Hn])
        A = A.at[v_rows].set(jnp.zeros((2, 3 * N), complex).at[jnp.arange(2), v_rows].set(1.0))
        b = b.at[v_rows].set(0.0)
        return jnp.linalg.solve(A, b)[2 * N:]

    hk = jax.vmap(solve_k, in_axes=(0, 1), out_axes=1)(jnp.arange(nmax + 1), Hk)
    hk_full = jnp.zeros((N, lon.size // 2 + 1), complex).at[:, : nmax + 1].set(hk)
    h = jnp.fft.irfft(hk_full * lon.size, n=lon.size, axis=1)
    return T_night + dT_eq * h


def sample_field(T_grid, grid, lat_q, lon_q):
    """Bilinear interpolation of T_grid (nlat, nlon) at (lat_q, lon_q) [rad], periodic in longitude."""
    lat, lon, _ = grid
    il = jnp.clip((lat_q - lat[0]) / (lat[1] - lat[0]), 0.0, lat.size - 1.000001)
    jl = jnp.mod(lon_q + jnp.pi, 2.0 * jnp.pi) / (lon[1] - lon[0])
    i0 = jnp.floor(il).astype(jnp.int32)
    j0 = jnp.floor(jl).astype(jnp.int32) % lon.size
    j1 = (j0 + 1) % lon.size
    wi, wj = il - i0, jl - jnp.floor(jl)
    T00, T01 = T_grid[i0, j0], T_grid[i0, j1]
    T10, T11 = T_grid[i0 + 1, j0], T_grid[i0 + 1, j1]
    return (1 - wi) * ((1 - wj) * T00 + wj * T01) + wi * ((1 - wj) * T10 + wj * T11)


def terminator_to_latlon(phi, theta):
    """(lat, lon) [rad] at terminator azimuth ``phi`` and zenith angle ``theta``.

    phi: clockwise from north in the sky plane (< 0 evening, > 0 morning, +-pi/2 equator).
    theta: from the terminator plane along the ray (< 0 dayside, > 0 nightside).
    Conventions of ``RT_trans_geometry``.
    """
    x = jnp.sin(theta)                         # towards the observer (nightside)
    e = -jnp.sin(phi) * jnp.cos(theta)         # towards the evening limb (east)
    z = jnp.cos(phi) * jnp.cos(theta)          # north
    return jnp.arcsin(jnp.clip(z, -1.0, 1.0)), jnp.arctan2(e, -x)


def required_params(model: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """(required, optional) parameters of a field model (``hp`` also needs ``c_wave`` or ``T_eq`` + ``mu_wave``)."""
    if model == YLM_MODEL:
        return SH_PARAMS[:1], SH_PARAMS[1:]
    if model == KELP_MODEL:
        return KELP_PARAMS, tuple(KELP_OPTIONAL)
    if model == SHPOS_MODEL:
        return SHPOS_PARAMS, tuple(SHPOS_OPTIONAL)
    if model == "ca":
        return ("T_nightside", "dT_eq", "log_10_eps", "Lam_jet"), ()
    if model == "hp":
        return (("T_nightside", "dT_eq", "log_10_tau_rad", "U_over_c", "P_rot", "R_p"),
                ("c_wave", "T_eq", "mu_wave", "kappa_ad", "Lam_jet", "log_10_tau_drag"))
    raise ValueError(f"physics.sw_model must be one of {SW_MODELS}, got {model!r}.")


_AMPLITUDE = ("T_nightside", "dT_eq", "T_term", "dT_DN")


def shape_params(model: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """(required, optional) parameters of the ``two_profile`` shape h (no amplitudes)."""
    need, opt = required_params(model)
    return tuple(k for k in need if k not in _AMPLITUDE), tuple(k for k in opt if k not in _AMPLITUDE)


def missing_params(model: str, names, mode: str = "isothermal", anchor: str = "nightside") -> list:
    """Required parameters of ``model`` missing from ``names`` (incl. ``hp`` wave speed, anchor amplitudes)."""
    names = set(names)
    need, _ = shape_params(model) if mode == "two_profile" else required_params(model)
    if anchor != "nightside":
        need = tuple(k for k in need if k not in ANCHOR_PARAMS["nightside"]) + ANCHOR_PARAMS[anchor]
    missing = [k for k in need if k not in names]
    if model == "hp" and "c_wave" not in names:
        missing += [k for k in ("T_eq", "mu_wave") if k not in names]
    return missing


def wave_speed(params: Dict[str, jnp.ndarray]):
    """Gravity-wave speed c [m s^-1]: ``c_wave``, else sqrt(kappa R T_eq / mu) (``T_eq`` [K],
    ``mu_wave`` [g mol^-1], ``kappa_ad`` default 2/7)."""
    if "c_wave" in params:
        return params["c_wave"]
    kappa = params.get("kappa_ad", 2.0 / 7.0)
    return jnp.sqrt(kappa * R_gas_SI * 1e3 / params["mu_wave"] * params["T_eq"])


def sw_field(model: str, params: Dict[str, jnp.ndarray], grid, nmax: int = 6):
    """T(lat, lon) on the solve grid for ``model``."""
    if model == "ca":
        return field_CA(params["T_nightside"], params["dT_eq"], params["log_10_eps"], params["Lam_jet"], grid)
    if model == "hp":
        a = params["R_p"] * R_jup * 1e-2                  # cm -> m
        Omega = 2.0 * jnp.pi / (params["P_rot"] * _DAY)
        tau_drag = 10.0 ** params["log_10_tau_drag"] if "log_10_tau_drag" in params else None
        return field_HP(params["T_nightside"], params["dT_eq"], params["log_10_tau_rad"], params["U_over_c"],
                        a, Omega, wave_speed(params), grid, nmax=nmax, tau_drag=tau_drag,
                        Lam_jet=params.get("Lam_jet"))
    raise ValueError(f"physics.sw_model must be one of {SW_MODELS}, got {model!r}.")


def sh_basis(lat, lon, xp=jnp):
    """Basis [1, y, z^2 - 1/2, x, x y, x^2] (..., 6); x substellar, y east (evening), z north."""
    lat, lon = xp.broadcast_arrays(lat, lon)
    x = xp.cos(lat) * xp.cos(lon)
    y = xp.cos(lat) * xp.sin(lon)
    z = xp.sin(lat)
    return xp.stack([xp.ones_like(x), y, z ** 2 - 0.5, x, x * y, x ** 2], axis=-1)


def sh_coeffs(params, xp=jnp):
    """Basis coefficients [K] from the parameters (missing = 0)."""
    g = lambda k: xp.asarray(params.get(k, 0.0), dtype=float)
    return xp.stack([g("T_term"), 0.5 * g("dT_EW"), -g("dT_pole"), 0.5 * g("dT_DN"), 0.5 * g("dT_DNa"), g("dT_xx")])


def T_sh(lat, lon, coeffs, T_floor=None, softness: float = 20.0):
    """T [K] at (lat, lon) from ``sh_coeffs``, optional smooth floor."""
    T = sh_basis(lat, lon) @ coeffs
    if T_floor is not None:
        T = T_floor + softness * jax.nn.softplus((T - T_floor) / softness)
    return T


# physics.sh_fields (isothermal): per-column parameter as an SH field in physical units, zone-mean per column
# e.g. prefix cld_: cld_term, cld_dEW, cld_dpole, ... in the T-field basis (sh_coeffs)
# <prefix>term required, others default 0; no floor
SH_FIELD_SUFFIXES = ("term", "dEW", "dpole", "dDN", "dDNa", "dxx")


def parse_sh_fields(phys) -> tuple:
    """((column param, prefix), ...) from ``physics.sh_fields`` ({param: {prefix: p}} or {param: p})."""
    raw = getattr(phys, "sh_fields", None)
    if raw is None:
        return ()
    if not isinstance(raw, dict):
        raw = {k: getattr(raw, k) for k in vars(raw)} if hasattr(raw, "__dict__") else dict(raw)
    out = []
    for target, spec in raw.items():
        if isinstance(spec, str):
            prefix = spec
        else:
            spec = spec if isinstance(spec, dict) else {k: getattr(spec, k) for k in vars(spec)}
            prefix = spec.get("prefix")
        if not prefix or not str(prefix).strip():
            raise ValueError(f"physics.sh_fields.{target}: give a non-empty prefix (e.g. {{prefix: cld_}}).")
        out.append((str(target), str(prefix).strip()))
    prefixes = [p for _, p in out]
    if len(set(prefixes)) != len(prefixes):
        raise ValueError(f"physics.sh_fields: prefixes must differ, got {prefixes}.")
    return tuple(out)


def sh_field_names(prefix: str) -> Tuple[str, ...]:
    return tuple(prefix + k for k in SH_FIELD_SUFFIXES)


def sh_field_function(prefix: str, params: Dict[str, jnp.ndarray]):
    """f(lat, lon) of the SH field <prefix>term, <prefix>dEW, ... (physical units)."""
    c = sh_coeffs({t: params[prefix + k] for t, k in zip(SH_PARAMS, SH_FIELD_SUFFIXES) if prefix + k in params})
    return lambda la, lo: sh_basis(la, lo) @ c


def sh_derived(params, T_floor=None, softness: float = 20.0, nlat: int = 181):
    """Derived T [K] (numpy): equatorial and limb-mean evening / morning, pole, substellar, antistellar,
    and hotspot proxy atan2(dT_EW, dT_DN) [deg]. Limb mean uniform in latitude (= limb angle)."""
    import numpy as np
    lat = np.linspace(-0.5 * np.pi, 0.5 * np.pi, nlat)
    c = sh_coeffs(params)
    f = lambda la, lo: np.asarray(T_sh(jnp.asarray(la), jnp.asarray(lo), c, T_floor, softness))
    TE, TM = f(lat, 0.5 * np.pi), f(lat, -0.5 * np.pi)
    return {"T_E_eq": float(TE[nlat // 2]), "T_M_eq": float(TM[nlat // 2]),
            "T_E_limb": float(TE.mean()), "T_M_limb": float(TM.mean()), "T_pole": float(TE[-1]),
            "T_sub": float(f(0.0, 0.0)), "T_anti": float(f(0.0, np.pi)),
            "hotspot_proxy_deg": float(np.degrees(np.arctan2(float(c[1]), float(c[3]))))}


def terminator_limb_means(settings: SWSettings, params: Dict[str, jnp.ndarray], nlat: int = 180):
    """Evening / morning terminator (theta = 0) means of the field T and ``physics.sh_fields`` (isothermal).

    Uniform in latitude (= limb angle). Returns {"T_field_eve", "T_field_morn", "<param>_eve",
    "<param>_morn"}, comparable across 1.5D / 2D / 3D (1.5D: _east / _west). Raw SH coefficients are
    not: the limb-mean evening - morning of <p>dEW y is (2 / pi) <p>dEW. Midpoint rule, O(nlat^-2).
    """
    if settings.mode != "isothermal":
        raise NotImplementedError("terminator_limb_means: T_field_mode isothermal only (two_profile mixes anchor profiles).")
    lat = -0.5 * jnp.pi + (jnp.arange(nlat) + 0.5) * (jnp.pi / nlat)
    fns = {"T_field": field_function(settings, params, make_grid(settings.nlat, settings.nlon))[0]}
    fns.update({tgt: sh_field_function(pre, params) for tgt, pre in settings.sh_fields})
    out = {}
    for name, f in fns.items():
        out[f"{name}_eve"] = jnp.mean(f(lat, jnp.full_like(lat, 0.5 * jnp.pi)))     # east = evening
        out[f"{name}_morn"] = jnp.mean(f(lat, jnp.full_like(lat, -0.5 * jnp.pi)))
    return out


def sh_to_ylm(params, nlat: int = 96, nlon: int = 192):
    """Unfloored field projected onto orthonormal real Y_lm (numpy): {Y00, Y11c, Y11s, Y22s, Y22c, Y20} [K]."""
    import numpy as np
    xg, wg = np.polynomial.legendre.leggauss(nlat)
    LAT, LON = np.meshgrid(np.arcsin(xg), np.linspace(-np.pi, np.pi, nlon, endpoint=False), indexing="ij")
    W = wg[:, None] * (2.0 * np.pi / nlon)
    T = sh_basis(LAT, LON, np) @ np.asarray(sh_coeffs(params))
    x, y, z = np.cos(LAT) * np.cos(LON), np.cos(LAT) * np.sin(LON), np.sin(LAT)
    Y = np.stack([0.5 * np.sqrt(1 / np.pi) * np.ones_like(x), np.sqrt(3 / (4 * np.pi)) * x,
                  np.sqrt(3 / (4 * np.pi)) * y, 0.5 * np.sqrt(15 / np.pi) * x * y,
                  0.25 * np.sqrt(15 / np.pi) * (x ** 2 - y ** 2), 0.25 * np.sqrt(5 / np.pi) * (3 * z ** 2 - 1)], -1)
    return dict(zip(("Y00", "Y11c", "Y11s", "Y22s", "Y22c", "Y20"), np.einsum("ij,ijk->k", W * T, Y)))


def sh_project_map(lat, lon, T, weights=None):
    """Weighted least-squares SH parameters of a T(lat, lon) map (numpy); weights e.g. cos(lat) x band mask."""
    import numpy as np
    B = sh_basis(np.asarray(lat), np.asarray(lon), np).reshape(-1, 6)
    w = np.ones(B.shape[0]) if weights is None else np.asarray(weights, float).ravel()
    c, *_ = np.linalg.lstsq(B * np.sqrt(w)[:, None], np.asarray(T).ravel() * np.sqrt(w), rcond=None)
    return {"T_term": c[0], "dT_EW": 2 * c[1], "dT_pole": -c[2], "dT_DN": 2 * c[3], "dT_DNa": 2 * c[4], "dT_xx": c[5]}


def sh_positive_params(params, xp=jnp):
    """SH parameters {T_term, dT_EW, dT_DN} [K] of the positive dipole."""
    T_term = params["T_term"]
    A = params["A_frac"] * (T_term - params.get("T_min", SHPOS_OPTIONAL["T_min"]))
    off = xp.deg2rad(params["hotspot_offset"])
    return {"T_term": T_term, "dT_EW": 2.0 * A * xp.sin(off), "dT_DN": 2.0 * A * xp.cos(off)}


def T_kelp(lat, lon, params, T_floor=None, softness: float = 20.0):
    """kelp h_11 temperature [K] at (lat, lon), lon east > 0.

    mu = cos(colat) = sin(lat); phase lon + pi/2 - hotspot_offset (kelp offset sign flipped), so the
    equatorial maximum is at lon = hotspot_offset."""
    g = lambda k: params[k] if k in params else KELP_OPTIONAL[k]
    a, w, C = g("alpha_fluid"), g("omega_drag"), params["C_11"]
    mu = jnp.sin(lat)
    mt = a * mu
    H1, H2 = 2.0 * mt, 4.0 * mt ** 2 - 2.0
    ph = lon + 0.5 * jnp.pi - jnp.deg2rad(params["hotspot_offset"])
    h = C / (w ** 2 * a ** 4 + 1.0) * jnp.exp(-0.5 * mt ** 2) * (mu * H1 * jnp.cos(ph) + a * w * (mt * H1 - H2) * jnp.sin(ph))
    T = params["T_eq_irr"] * (1.0 - g("A_B")) ** 0.25 * (1.0 + h)
    if T_floor is not None:
        T = T_floor + softness * jax.nn.softplus((T - T_floor) / softness)
    return T


def field_function(settings: SWSettings, params: Dict[str, jnp.ndarray], grid):
    """(T_fn(lat, lon), T on the grid) for ``settings.model``; shallow water interpolated, harmonics exact."""
    if settings.model == YLM_MODEL:
        c = sh_coeffs(params)
        T_fn = lambda la, lo: T_sh(la, lo, c, settings.T_floor, settings.floor_softness)
        lat, lon, _ = grid
        return T_fn, T_fn(lat[:, None], lon[None, :])
    if settings.model == SHPOS_MODEL:
        c = sh_coeffs(sh_positive_params(params))
        T_fn = lambda la, lo: T_sh(la, lo, c)
        lat, lon, _ = grid
        return T_fn, T_fn(lat[:, None], lon[None, :])
    if settings.model == KELP_MODEL:
        T_fn = lambda la, lo: T_kelp(la, lo, params, settings.T_floor, settings.floor_softness)
        lat, lon, _ = grid
        return T_fn, T_fn(lat[:, None], lon[None, :])
    if settings.anchor == "irradiation":
        # Kelp-style: T = T_0 [1 + C_sw (S - <S>_area)], T_0 = T_eq_irr (1 - A_B)^(1/4) = area-mean T
        S = sw_field(settings.model, {**params, "T_nightside": 0.0, "dT_eq": 1.0}, grid, settings.nmax)
        w = jnp.cos(grid[0])[:, None] * jnp.ones_like(S)
        S_bar = jnp.sum(w * S) / jnp.sum(w)
        T0 = params["T_eq_irr"] * (1.0 - params.get("A_B", 0.0)) ** 0.25

        def T_fn(la, lo):
            T = T0 * (1.0 + params["C_sw"] * (sample_field(S, grid, la, lo) - S_bar))
            if settings.T_floor is not None:
                T = settings.T_floor + settings.floor_softness * jax.nn.softplus((T - settings.T_floor) / settings.floor_softness)
            return T
        return T_fn, T0 * (1.0 + params["C_sw"] * (S - S_bar))
    if settings.anchor == "terminator":
        # Terminator-anchored: T = T_term + dT_eq (S - <S>_ring) [K]
        S = sw_field(settings.model, {**params, "T_nightside": 0.0, "dT_eq": 1.0}, grid, settings.nmax)
        phi_r = jnp.linspace(-jnp.pi, jnp.pi, 361)[:-1]
        la_r, lo_r = terminator_to_latlon(phi_r, jnp.zeros_like(phi_r))
        S_bar = jnp.mean(sample_field(S, grid, la_r, lo_r))

        def T_fn(la, lo):
            T = params["T_term"] + params["dT_eq"] * (sample_field(S, grid, la, lo) - S_bar)
            if settings.T_floor is not None:
                T = settings.T_floor + settings.floor_softness * jax.nn.softplus((T - settings.T_floor) / settings.floor_softness)
            return T
        return T_fn, params["T_term"] + params["dT_eq"] * (S - S_bar)
    T_grid = sw_field(settings.model, params, grid, settings.nmax)
    return (lambda la, lo: sample_field(T_grid, grid, la, lo)), T_grid


def h_function(settings: SWSettings, params: Dict[str, jnp.ndarray], grid):
    """(h_fn(lat, lon), h on the grid): field shape min-max normalised to [0, 1] on the solve grid.

    Amplitudes fixed (T_nightside = 0, dT_eq = 1; T_term = 0, dT_DN = 1, no floor): other ``sh``
    parameters are ratios to dT_DN."""
    lat, lon, _ = grid
    if settings.model == YLM_MODEL:
        c = sh_coeffs({**params, "T_term": 0.0, "dT_DN": 1.0})
        f = lambda la, lo: T_sh(la, lo, c)
        F = f(lat[:, None], lon[None, :])
    else:
        F = sw_field(settings.model, {**params, "T_nightside": 0.0, "dT_eq": 1.0}, grid, settings.nmax)
        f = lambda la, lo: sample_field(F, grid, la, lo)
    lo_, span = jnp.min(F), jnp.maximum(jnp.max(F) - jnp.min(F), 1e-12)
    return (lambda la, lo: (f(la, lo) - lo_) / span), (F - lo_) / span


@dataclass(frozen=True)
class MapSpec:
    """Weight-map specification (``physics.maps``, see module docstring)."""
    kind: str                                  # h | const | step | field | one_minus
    of: Optional["MapSpec"] = None
    threshold: object = None                   # parameter base name or number (step)
    width: float = 0.05
    side: str = "below"
    model: Optional[str] = None                # field
    prefix: str = ""
    value: float = 1.0                         # const


MAP_TYPES = ("h", "const", "step", "field", "one_minus")
_H = MapSpec("h")


def parse_map(raw) -> MapSpec:
    """``MapSpec`` from YAML (string, number, dict or namespace)."""
    if raw is None:
        return _H
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        if not 0.0 <= float(raw) <= 1.0:
            raise ValueError(f"physics.maps: a constant weight must be in [0, 1], got {raw}.")
        return MapSpec("const", value=float(raw))
    if isinstance(raw, str):
        if raw.strip().lower() == "h":
            return _H
        raise ValueError(f"physics.maps: a map is h, a number, or a dict with type (got {raw!r}).")
    d = dict(vars(raw)) if hasattr(raw, "__dict__") else dict(raw)
    kind = str(d.pop("type", "")).strip().lower()
    if kind == "h":
        return _H
    if kind == "step":
        thr = d.pop("threshold", None)
        if thr is None:
            raise ValueError("physics.maps: a step map needs threshold (a _joint parameter name or a number).")
        side = str(d.pop("side", "below")).strip().lower()
        if side not in ("below", "above"):
            raise ValueError(f"physics.maps: step side must be below or above, got {side!r}.")
        spec = MapSpec("step", of=parse_map(d.pop("of", "h")), threshold=thr,
                       width=float(d.pop("width", 0.05)), side=side)
        if spec.width <= 0.0:
            raise ValueError("physics.maps: step width must be > 0.")
    elif kind == "field":
        model = str(d.pop("model", "")).strip().lower()
        model = {"sh": YLM_MODEL, "spherical_harmonic": YLM_MODEL}.get(model, model)
        if model not in SW_MODELS + (YLM_MODEL,):
            raise ValueError(f"physics.maps: field model must be ca, hp or sh, got {model!r}.")
        spec = MapSpec("field", model=model, prefix=str(d.pop("prefix", "")))
    elif kind == "one_minus":
        spec = MapSpec("one_minus", of=parse_map(d.pop("of", "h")))
    else:
        raise ValueError(f"physics.maps: type must be one of step, field, one_minus, h; got {kind!r}.")
    if d:
        raise ValueError(f"physics.maps: unknown keys {sorted(d)} in a {kind} map.")
    return spec


def parse_maps(phys) -> Dict[str, MapSpec]:
    """``physics.maps`` as {key: MapSpec}, always with ``default`` (h)."""
    raw = getattr(phys, "maps", None)
    d = {} if raw is None else (dict(vars(raw)) if hasattr(raw, "__dict__") else dict(raw))
    out = {str(k): parse_map(v) for k, v in d.items()}
    out.setdefault("default", _H)
    return out


def map_requirements(spec: MapSpec):
    """(threshold parameter names, [(model, prefix)] fields) used by a map."""
    thr, fields = [], []
    if spec.kind == "step" and isinstance(spec.threshold, str):
        thr.append(spec.threshold)
    if spec.kind == "field":
        fields.append((spec.model, spec.prefix))
    if spec.of is not None:
        t, f = map_requirements(spec.of)
        thr += t
        fields += f
    return thr, fields


def map_function(spec: MapSpec, settings: SWSettings, params: Dict[str, jnp.ndarray], grid,
                 h_fn: Callable) -> Callable:
    """w(lat, lon) of ``spec``; ``h_fn`` is the T_field shape (``h_function``)."""
    if spec.kind == "h":
        return h_fn
    if spec.kind == "const":
        return lambda la, lo: jnp.full(jnp.broadcast_shapes(jnp.shape(la), jnp.shape(lo)), spec.value)
    if spec.kind == "one_minus":
        f = map_function(spec.of, settings, params, grid, h_fn)
        return lambda la, lo: 1.0 - f(la, lo)
    if spec.kind == "step":
        f = map_function(spec.of, settings, params, grid, h_fn)
        thr = params[spec.threshold] if isinstance(spec.threshold, str) else float(spec.threshold)
        sgn = 1.0 if spec.side == "below" else -1.0
        return lambda la, lo: jax.nn.sigmoid(sgn * (thr - f(la, lo)) / spec.width)
    if spec.kind == "field":
        n = len(spec.prefix)
        own = {k[n:]: v for k, v in params.items() if spec.prefix and k.startswith(spec.prefix)}
        return h_function(replace(settings, model=spec.model), {**params, **own}, grid)[0]
    raise ValueError(f"unknown map type {spec.kind!r}")


def zone_maps(specs: Dict[str, MapSpec], settings: SWSettings, params: Dict[str, jnp.ndarray], grid,
              phi_edges, theta_edges):
    """(h on the grid, {key: zone weights (ncol,), sector-major}), plus ``__h__`` (zone-mean shape)."""
    h_fn, h_grid = h_function(settings, params, grid)
    zone = lambda f: zone_temperatures(f, phi_edges, theta_edges, settings.n_sub).reshape(-1)
    out = {"__h__": zone(h_fn)}
    for k, spec in specs.items():
        out[k] = out["__h__"] if spec.kind == "h" else zone(map_function(spec, settings, params, grid, h_fn))
    return h_grid, out


def zone_temperatures(T_fn, phi_edges, theta_edges, n_sub: int = 3):
    """Zone-mean T_fn(lat, lon) (nsector, nslice), sector-major.

    Average over n_sub x n_sub sub-zone centres of [phi_j, phi_j+1] x [theta_k, theta_k+1] (uniform in angle).
    """
    f = (jnp.arange(n_sub) + 0.5) / n_sub
    phi_s = phi_edges[:-1, None] + jnp.diff(phi_edges)[:, None] * f[None, :]          # (nsec, n_sub)
    th_s = theta_edges[:-1, None] + jnp.diff(theta_edges)[:, None] * f[None, :]       # (nsl, n_sub)
    P = phi_s[:, None, :, None]
    Th = th_s[None, :, None, :]
    lat, lon = terminator_to_latlon(P, Th)                                             # (nsec, nsl, n_sub, n_sub)
    return jnp.mean(T_fn(lat, lon), axis=(-2, -1))


def zone_theta_edges(n_slice_dn: int, beta_deg: float):
    """Zenith-slice edges (n_slice_dn + 3,) and centres: day (-pi/2 .. -beta/2), ``n_slice_dn`` across
    beta, night (beta/2 .. pi/2); n_slice_dn = 0: halves meet at theta = 0."""
    half = 0.5 * jnp.pi
    if n_slice_dn == 0:
        inner = jnp.zeros(1)
    else:
        b = jnp.deg2rad(beta_deg)
        inner = -0.5 * b + jnp.arange(n_slice_dn + 1) * (b / n_slice_dn)
    edges = jnp.concatenate([jnp.array([-half]), inner, jnp.array([half])])
    return edges, 0.5 * (edges[:-1] + edges[1:])
