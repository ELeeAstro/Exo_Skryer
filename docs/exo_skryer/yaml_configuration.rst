******************************
YAML Configuration Reference
******************************

This page documents the structure of Exo_Skyrer's ``retrieval_config.yaml`` and
lists the available *string/enum* options for each configuration field.

Exo_Skryer loads YAML with :py:func:`yaml.safe_load` and converts nested dicts to
dot-accessible namespaces (see ``exo_skryer/read_yaml.py``). In YAML, prefer
using ``null`` for "no value" rather than the literal string ``"None"``.

High-level structure
====================

The configuration has these top-level blocks:

* ``data``: input paths (obs, obs_east/obs_west, stellar, NASA9)
* ``physics``: model scheme selectors (T-P, chemistry, RT, opac toggles)
* ``opac``: opacity registries and wavelength grid controls
* ``params``: retrieval parameter list (priors + fixed values)
* ``easychem_jax``: explicit species/elements/solver config for EasyChem chemistry (optional)
* ``fastchem_grid_jax``: FastChem 5D grid interpolation config (optional)
* ``atmodeller``: explicit species-network/solver config for Atmodeller chemistry (optional)
* ``quench_approx``: quenched-chemistry species config (optional)
* ``sampling``: sampler engine selection and hyperparameters
* ``runtime``: platform selection (CPU/CUDA/ROCm) and basic runtime knobs

Minimal skeleton
----------------

.. code-block:: yaml

   data:
     obs: path/to/obs.txt
     obs_east: null
     obs_west: null
     obs_cov: null
     stellar: null
     nasa9: null

   physics:
     nlay: 99
     vert_Tp: Guillot
     vert_alt: p_ref
     vert_chem: constant_vmr_clr
     vert_mu: dynamic
     vert_cloud: None

     opac_line: ck
     opac_ray: None
     opac_cia: ck
     opac_cloud: None
     opac_special: None
     cloud_dist: mono

     rt_scheme: transit_1d
     emission_mode: planet
     em_scheme: eaa
     contri_func: false
     refraction: None

   opac:
     wl_master: ../../opac_data/ck/wl_ck_R1000.txt
     full_grid: false
     ck: true
     ck_mix: RORR
     T_interp: pchip
     line: []
     ray: null
     cia: []
     special: null
     cloud: null

   params: []

   sampling:
     engine: dynesty
     dynesty: {nlive: 1000, dlogz: 0.1}

   runtime:
     platform: cpu
     threads: 1


data
====

``data.obs``
  Path to the observational data text file. Required.

  *Type*: string (absolute path, or relative to the experiment directory).

  *Format*: whitespace/CSV-like with at least 4 numeric columns::

    wl[um]  dwl[um]  y  dy

  Optional extra columns:

  * 5th numeric column: asymmetric error (``dy_minus``); the code uses
    ``max(dy_plus, dy_minus)``.
  * Next column: per-point response mode: ``boxcar``, a Gaussian line-spread
    function (``gauss:<FWHM in pixels>``, e.g. ``gauss:2.2`` for NIRSpec PRISM, or
    ``gauss_R:<R>``) or a filter bandpass name (see :doc:`preparing_obs_data`).
  * Next column: offset group label; if present, define ``offset_<group>`` in
    ``params`` (in **ppm**) to fit per-instrument/group offsets.

``data.obs_east`` / ``data.obs_west``
  Separate east/west limb observation files for ``physics.rt_scheme: transit_1_5d``.
  Both must be set for 1.5D transit retrievals.

  *Type*: string path or ``null``.

  *Format*: same as ``data.obs``.

``data.obs_cov``
  Optional measured covariance matrix of the data, N x N in the order of the
  data points (for limb spectra: the ``obs_east`` rows, then the ``obs_west``
  rows), in the units of the data squared (half-annulus depths for
  ``transit_1_5d``: scale a covariance of full limb depths by 1/4). The
  likelihood becomes the multivariate normal with this covariance; the error
  column of the data file is then only used for plots and is replaced by
  ``sqrt(diag C)``. The jitter ``c`` is added to the diagonal (additive) or
  scales the whole matrix (multiplicative). The matrix must not couple points
  of two different integrated-out offset groups; sampled offsets have no such
  restriction.

  *Type*: string path or ``null``.

  *Format*: ``.npy``, a FITS file with a square image extension, or a
  whitespace text table.

``data.stellar``
  Optional stellar spectrum file used for planet emission contrast (only needed
  when ``physics.rt_scheme: emission_1d`` or ``emission_1_5d`` and ``physics.emission_mode: planet``).

  *Type*: string path or ``null``.

  *Format*: at least two columns ``wl[um]  flux``. Interpolated in log-space.

``data.nasa9``
  Path to the NASA-9 thermo-coefficient folder, required for RateJAX chemical
  equilibrium (``physics.vert_chem: CE_rate_jax`` / ``ce_rate_jax`` aliases) and
  for the EasyChem backend (``physics.vert_chem: easychem_jax``).

  *Type*: string path or ``null``.


physics
=======

Most ``physics`` fields are **scheme selectors** (strings). The selected scheme
determines which retrieval parameters (in ``params``) you must provide.

``physics.nlay``
  Number of atmospheric layers (integer). Default in code is 99.

``physics.vert_Tp`` (temperature profile)
  Selects the vertical temperature-pressure parameterization.

  *Supported values* (case-insensitive):

  * ``isothermal`` (alias: ``constant``)
  * ``Guillot``
  * ``Line``
  * ``Barstow``
  * ``strat_rcb`` (aliases: ``barstow_rcb``, ``rcb``)
  * ``Milne``
  * ``Modified_Milne`` (aliases: ``milne_2``, ``milne_modified``, ``modified_milne``)
  * ``picket_fence``
  * ``MandS`` (alias: ``mands``)
  * ``file``: temperatures from ``profile.tp_file`` (see `profile`_). The file's
    pressures become the model layers, so ``physics.nlay``, ``p_bot`` and
    ``p_top`` are not used.

  *Typical required parameters* (see :doc:`vert_Tp` for full details):

  * ``isothermal``: ``T_iso``
  * ``Guillot``: ``T_int, T_eq, log_10_k_ir, log_10_gam_v, log_10_g, f_hem``
  * ``Line``: ``T_int, T_eq, f_hem, log_10_k_ir, log_10_g, log_10_gam_v1, log_10_gam_v2, alpha``
  * ``Barstow``: ``T_strat`` (plus other fixed constants in the implementation)
  * ``strat_rcb``: ``T_strat, T_deep, log_10_p_strat, log_10_p_rcb`` (optional ``kappa_ad``, default 2/7).
    Isothermal ``T_strat`` above ``p_strat`` [log10 bar], linear in log p to ``T_deep`` at the
    radiative-convective boundary ``p_rcb``, a dry adiabat below. In multi-column models only
    ``T_strat`` varies per column: ``T_deep``, the two pressures and ``kappa_ad`` describe the shared
    interior and must be ``_joint``. Linear in (T_strat, T_deep), so two-profile mixing is exact and the
    field map effectively sets T_strat(lat, lon). With ``cloud_condensate`` and a slab spanning the grid,
    the condensation curve crossing of the ramp gives each column's cloud base (``T_deep`` must exceed
    T_cond at p_rcb, 1786 K for Mg2SiO4 at 10 bar and solar [M/H]).
  * ``Milne``: ``T_int, log_10_k_ir, log_10_g``
  * ``Modified_Milne``: ``T_int, log_10_k_ir, log_10_g, T_ratio, log_10_p_t, beta``
  * ``picket_fence``: ``T_int, T_eq, log_10_k_ir, log_10_gam_v, log_10_R, Beta, log_10_g, f_hem``
  * ``MandS``: ``a1, a2, log_10_P1, log_10_P2, log_10_P3, T_ref``

``physics.vert_alt`` (altitude / hydrostatic integration)
  Selects the altitude/height calculation.

  *Supported values*:

  * ``hypsometric`` (aliases: ``constant``, ``constant_g``, ``fixed``)
  * ``hypsometric_variable_g`` (aliases: ``variable``, ``variable_g``)
  * ``hypsometric_variable_g_pref`` (alias: ``p_ref``)

  *Typical required parameters* (see :doc:`vert_alt`):

  * ``hypsometric``: ``log_10_g``
  * ``hypsometric_variable_g``: ``log_10_g, R_p``
  * ``hypsometric_variable_g_pref``: ``log_10_g, R_p, log_10_p_ref``

  Gravity can instead come from the planet mass (1D only):

  * ``M_p`` [M_jup] and ``R_p``, no ``log_10_g``: fixed mass, ``log_10_g = log10(G M_p / R_p^2)`` at
    ``R_p`` (POSEIDON's convention with a fixed mass and a free reference radius). Every kernel that
    reads ``log_10_g`` (T-p, chemistry, altitude) gets this value.
  * ``M_p`` and ``log_10_g``, no free ``R_p``: the radius follows, ``R_p = sqrt(G M_p / g)``.

``physics.vert_chem`` (chemistry)
  Selects the chemistry profile model.

  *Supported values*:

  * ``constant_vmr`` (aliases: ``constant``)
  * ``constant_vmr_clr`` (aliases: ``constant_clr``, ``clr``)
  * ``ce`` (aliases: ``chemical_equilibrium``, ``ce_fastchem_jax``, ``fastchem_jax``)
  * ``fastchem_grid_jax`` (aliases: ``ce_fastchem_grid``, ``fastchem_ce_grid``)
  * ``rate_ce`` (aliases: ``rate_jax``, ``ce_rate_jax``)
  * ``easychem_jax`` (alias: ``easychem``)
  * ``quench_approx`` (aliases: ``quench``)
  * ``atmodeller``
  * ``chemulator`` (alias: ``ce_chemulator``): bundled neural-network FastChem emulator
  * ``file``: VMRs from ``profile.vmr_file`` (see `profile`_)

  Notes:

  * For constant-VMR modes, the **trace species list is inferred** from the
    opacity configuration (line/ray/CIA/special). You then must provide either:
    ``log_10_f_<species>`` (constant VMR), or ``clr_<species>`` / ``log_10_f_<species>``
    (CLR constant VMR).
  * If CIA includes pairs with atomic H (e.g. ``H2-H`` or ``He-H``) **or** if
    H⁻ free-free is enabled, atomic hydrogen is required and you must include
    ``log_10_H_over_H2`` in ``params`` (constant-VMR modes derive ``H`` from the
    H2+He filler).
  * ``ce`` uses the FastChem-grid backend and requires parameters ``M_to_H`` and
    ``C_to_O`` plus a top-level ``fastchem_grid_jax`` block with required NPZ
    ``grid_path``.
  * ``fastchem_grid_jax`` requires parameters ``M_to_H`` and ``C_to_O`` and a top-level
    ``fastchem_grid_jax`` block with required NPZ ``grid_path``. The grid is interpolated
    with tensor-product PCHIP by default (``fastchem_grid_jax.solver.interp: pchip`` or
    ``linear``). ``ce`` and ``quench_approx`` use the same setting.
  * ``rate_ce`` requires ``data.nasa9`` and parameters ``M_to_H`` and ``C_to_O``.
  * ``easychem_jax`` requires ``data.nasa9``, parameters ``M_to_H`` and ``C_to_O``,
    and a top-level ``easychem_jax`` config block with explicit species list.
  * ``atmodeller`` requires parameters ``M_to_H`` and ``C_to_O`` and a top-level
    ``atmodeller`` config block.
  * ``quench_approx`` uses the FastChem-grid backend plus quenching; requires at
    least ``M_to_H, C_to_O, log_10_Kzz, log_10_g`` plus the
    ``fastchem_grid_jax`` and ``quench_approx`` config blocks.
  * ``physics.co_convention`` sets what ``M_to_H`` and ``C_to_O`` mean for every
    [M/H] + C/O backend: ``o_fixed`` (default, the FastChem and VULCAN convention) scales
    every metal by ``10**M_to_H``, keeps O = O_sun ``10**M_to_H`` and sets C = r O, so
    C + O grows with C/O; ``co_total`` (opt-in, as Chemulator) instead splits the scaled
    solar C + O total by the ratio, C = (C+O) r/(1+r), O = (C+O)/(1+r), so C/O leaves the
    metal budget unchanged.
    A FastChem grid carries its convention (``MH_CO`` and older grids = ``o_fixed``,
    ``MH_COtot`` grids = ``co_total``); a mismatch with an explicit key is an error,
    a ``co_total`` grid without the key prints a warning. Chemulator is always ``co_total``
    (its total also includes N and S).
  * For ``physics.rt_scheme: transit_1_5d``, these required names may be supplied
    as explicit 1.5D variants such as ``M_to_H_joint`` or paired
    ``M_to_H_east``/``M_to_H_west``.

``physics.vert_mu`` (mean molecular weight)
  *Supported values*:

  * ``dynamic`` (aliases: ``variable``, ``vmr``): compute from VMR each layer
  * ``constant`` (aliases: ``fixed``): requires parameter ``mu``
  * ``auto``: use ``mu`` if present, else compute from VMR
  * ``file``: the ``mu_amu`` column of ``profile.tp_file`` (needs ``vert_Tp: file``)

``physics.vert_cloud`` (vertical cloud mass profile)
  *Supported values*:

  * ``None`` / ``none`` / ``off`` / ``no_cloud``: no clouds
  * ``f_sed`` (alias: ``f_sed_profile``): power law above a cloud base (formerly ``exponential_decay_profile``)
  * ``f_sed_beta`` (alias: ``f_sed_beta_profile``): ``f_sed`` with an exponential drop-off above the base and a steep tail below
  * ``slab_profile`` (alias: ``slab``)
  * ``const_profile`` (aliases: ``const``, ``constant``)
  * ``file``: total condensate q_c from ``profile.cloud_file`` (see `profile`_)

  *Typical required parameters* (see :doc:`vert_cloud`):

  * ``f_sed``: ``log_10_q_c, log_10_f_sed, log_10_p_base``
  * ``f_sed_beta``: ``log_10_q_c, log_10_p_base, log_10_alpha_top, log_10_beta_0`` (optional ``alpha_bot``, default 20)
  * ``slab_profile``: ``log_10_q_c, log_10_p_top_slab, log_10_dp_slab``
  * ``const_profile``: ``log_10_q_c``

``physics.opac_line``
  Enables/disables line opacity and selects method.

  *Supported values*: ``os``, ``ck``, ``None``.

``physics.opac_ray``
  Rayleigh scattering toggle/mode.

  *Supported values*: ``os``, ``ck``, ``None``.

``physics.opac_cia``
  CIA toggle/mode.

  *Supported values*: ``os``, ``ck``, ``None``.

``physics.opac_cloud``
  Cloud opacity model selector.

  *Supported values*:

  * ``None`` (disable cloud opacity)
  * ``file``: per-species clouds from ``profile.cloud_file`` (see `profile`_)
  * ``grey_const``: grey opacity in every layer
  * ``grey_profile``: grey opacity only where ``vert_cloud`` gives ``q_c_lay > 0`` (alias: ``grey_slab``)
  * ``grey_qc``: grey opacity per gram of cloud times ``q_c_lay``, so it follows the profile shape; with
    ``vert_cloud: f_sed`` the opacity decays above the base as ``(P / P_base)^f_sed`` (alias: ``grey_decay``)
  * ``prt_deck_powerlaw``: petitRADTRANS opaque deck below ``log_10_p_cloud`` [bar] plus power-law opacity
    ``10**log_10_kappa_0 (lambda / 0.35 um)**gamma_scat`` [cm^2 g^-1] in every layer (alias: ``prt_cloud``)
  * ``deck_and_powerlaw`` (alias: ``powerlaw``)
  * ``deck_haze``, ``haze``, ``deck`` (aliases: ``poseidon_deck_haze``, ``poseidon_haze``,
    ``poseidon_deck``): exact analogues of POSEIDON's cloud models. Haze in every layer,
    kappa = n 10**``log_10_a_haze`` sigma_0 (lambda / 0.35 um)**``gamma_haze`` (sigma_0 = 5.31e-27 cm^2,
    the H2 Rayleigh cross section at 0.35 um; ``gamma_haze`` = -4 is Rayleigh-like); opaque deck in
    every layer with P_lay > 10**``log_10_p_deck`` bar (layer-centre switch, as POSEIDON). Pure
    extinction. No ``vert_cloud`` needed (use ``None``).
  * ``F18``
  * ``direct_nk`` (alias: ``nk``)
  * ``nk_f18_blend`` (alias: ``nk_f18``)
  * ``f18_skew`` (alias: ``f18_skewnormal``)
  * ``madt_rayleigh`` (aliases: ``madt-rayleigh``, ``mie_madt``)
  * ``lxmie`` (aliases: ``mie_full``, ``full_mie``)

  Cloud-opacity parameters depend on the chosen scheme (see :doc:`opacity_cloud`).

``physics.opac_special``
  Special opacity toggle (currently H⁻ bf/ff). This only controls whether the
  special opacity *kernel* runs; the special opacity tables themselves are
  enabled/disabled under ``opac.special``.

  *Supported values*: ``os``, ``ck``, ``on`` (all enable), or ``None``/``off``/``false``/``0``.

``physics.rt_scheme``
  Radiative transfer mode.

  *Supported values*: ``transit_1d``, ``transit_1_5d``, ``transit_1_5d_map``, ``transit_2d``,
  ``transit_3d``, ``emission_1d`` or ``emission_1_5d`` (``albedo_1d``, ``emission_2d`` and ``emission_3d`` are planned).

  Notes for ``emission_1_5d`` (two emitting columns, e.g. hot / cold dayside regions or a
  patchy brown dwarf; eclipse and brown-dwarf spectra):

  * Two independent 1D columns ``c1`` and ``c2``, each run through the ``emission_1d``
    model (same ``em_scheme``, ``emission_mode``, chemistry and clouds), mixed by area:
    ``F = f_area F_c1 + (1 - f_area) F_c2``. No viewing geometry: each column is a
    plane-parallel disc average, as in 1D.
  * Every YAML parameter name must end in ``_joint``, ``_c1`` or ``_c2``; ``c2`` may be an
    offset from ``c1`` with ``delta_<name>_c2``. ``f_area_joint`` (area fraction of
    ``c1``, clipped to [0, 1]) is required. The jitter is ``c_joint`` and offsets
    ``offset_<group>_joint``.
  * Keep shared quantities (``R_p``, ``log_10_g``, ``R_s``, ``D``, ``F_star``, ...) as
    ``_joint``. To avoid the c1/c2 label-switching degeneracy, order the columns with
    a ``delta_<name>_c2`` prior of one sign (e.g. ``delta_T_int_c2`` < 0: c2 colder).
  * ``f_cloud`` per column still works (each column can itself be partly cloudy).
  * ``return_highres`` adds ``hires_c1``/``hires_c2`` (each column over the whole disc),
    their ``_scaled`` area-weighted shares, the binned versions, and ``atm`` with a
    leading column axis; ``contrib_func`` is the flux-weighted mix.
  * Cost: two columns, about twice ``emission_1d``.

  All transmission geometries use one ray-tracing path (TRIDENT geometry; MacDonald &
  Lewis 2022): each column is a full 1D atmosphere, and rays use a grid shared by all
  columns. Columns share the radius ``R_p`` at ``p_ref``; a ray that passes below a
  column's bottom is opaque.

  Notes for ``transit_1_5d`` (two half-annulus sectors: east = evening, west = morning):

  * Use ``data.obs_east`` and ``data.obs_west`` to fit separate limb spectra
    (half-annulus depths, i.e. 0.5 x (R_limb / R_s)^2). If only ``data.obs`` is
    supplied, the model compares the sum of the two half-annulus spectra to it.
  * Every YAML parameter name must end in ``_joint``, ``_east``, or ``_west``.
  * Use ``_joint`` for shared quantities; use paired ``_east``/``_west`` entries
    for limb-specific quantities, or one limb as an offset from the other with
    ``delta_<name>_west`` (``<name>_west = <name>_east + delta``).
  * ``M_p``-based radius/gravity inference is not supported; provide explicit
    ``log_10_g_east``/``log_10_g_west`` or a shared ``log_10_g_joint``.
  * ``physics.contri_func: true`` is not supported.

  Multi-D transmission geometries (renamed 2026-12-06; the old ``transit_2d`` is now
  ``transit_1_5d_map``, and the old ``transit_3d`` with ``sw_n_phi: 2`` is now ``transit_2d``):

  ==================== ============================================ =========================== ============================
  ``rt_scheme``        columns                                      latitude bins per limb      along-ray (day-night) slices
  ==================== ============================================ =========================== ============================
  ``transit_1_5d``     two independent limb columns (``_east`` /    1                           none
                       ``_west`` parameters)
  ``transit_1_5d_map`` one column per limb, set by a horizontal     1 (``sw_n_phi`` sets only   none (field averaged over
                       map averaged over the terminator band        the latitude averaging)     the terminator band)
  ``transit_2d``       "orange slices": the limb cut along the ray  1 (``sw_n_phi: 2``)         ``n_slice_dn`` (default 8)
                       into day / transition / night columns                                    over ``sw_beta_dn`` (80 deg)
  ``transit_3d``       true 3D: pie sectors x along-ray slices      ``sw_n_phi`` / 2 (default   ``n_slice_dn`` (default 8)
                                                                    ``sw_n_phi: 4`` = 2)        over ``sw_beta_dn`` (80 deg)
  ==================== ============================================ =========================== ============================

  ``transit_1d`` and ``transit_1_5d`` build one atmosphere per limb (``exo_skryer/trans_scheme_limb.py``).
  ``transit_1_5d_map``, ``transit_2d`` and ``transit_3d`` always use the field model
  (``exo_skryer/trans_scheme_field.py``): a horizontal temperature field, ``physics.T_field``
  (default ``kelp``), sets every column. ``transit_2d`` and ``transit_3d`` share one code path
  (``transit_2d`` is ``transit_3d`` with one latitude bin per limb). The 8 x 10 deg slicing default keeps the clear-sky shape error at a few ppm for
  strong day-night contrasts (the older 4 x 10 deg slicing, still the default for ``transit_1_5d_map``'s
  band average, gave ~85 ppm at C_11 = 0.5 in a kelp map test).

  Notes for ``transit_1_5d_map`` (mapped limbs: east-west structure, no day-night structure):

  * Azimuthal sectors around the terminator, each one column along the whole chord, set by the
    field model (``physics.T_field``, below). For two independent limb columns use
    ``transit_1_5d``. Day-night structure needs ``transit_2d`` / ``transit_3d``.
  * Fits the evening / morning limb spectra (``data.obs_east`` / ``data.obs_west``, half-annulus
    depths, optional ``obs_cov``) or the whole-terminator spectrum.
  * ``M_p``, ``physics.contri_func: true`` and ``ck_mix: PRAS`` are not supported.

  Shallow-water temperature field (``physics.T_field: shallow_water``; ``exo_skryer/shallow_water.py``):

  * For ``transit_1_5d_map``, ``transit_2d`` and ``transit_3d``. A terminator temperature field
    T(lat, lon) is solved on a fixed grid (``physics.sw_nlat`` x ``sw_nlon``, default 61 x 64) and
    averaged over the zones of ``physics.sw_n_phi`` northern sectors (even; evening and morning split
    at the pole, mirrored south; ``sw_n_sub`` x ``sw_n_sub`` sub-samples per zone, default 3).
  * ``transit_1_5d_map``: one full-chord column per limb, set by the field averaged over the
    terminator band ``|theta| <= physics.sw_beta_dn / 2`` (default 40 deg). ``sw_n_phi`` (default 2)
    sectors are averaged into each limb column (clear-sky test: 4 cuts the latitude-averaging error from ~4 to ~1 ppm).
  * ``transit_2d`` (orange slices; ``sw_n_phi`` must be 2) and ``transit_3d`` (``sw_n_phi`` default 4
    = 2 latitude bins per limb): per sector (2 + ``physics.n_slice_dn``) slices: a dayside slice,
    ``n_slice_dn`` (default 8) slices across ``sw_beta_dn`` (default 80 deg) centred on the
    terminator, a nightside slice. The spectrum sees only ``|theta| <~ 10 deg`` (~99% of the slant optical
    depth for HD 209458b, ~90% for WASP-39b), so the evening / morning limb diagnostics
    (``exo_skryer.limb_summary``) average only the slices inside ``physics.limb_band_deg`` (default
    20 deg, capped at the scheme's band; ``None`` = the whole ``sw_beta_dn`` band). Diagnostics only:
    the spectrum does not depend on it.
  * ``T_field_mode: isothermal`` (default, ``vert_Tp: isothermal``): every column isothermal at its
    zone's temperature, with the shared chemistry and clouds. ``two_profile``: see below. Note h is
    normalised over the whole sphere (1 at the hottest point), so terminator columns usually sit at
    small h.
  * ``physics.sw_model: ca`` (default; Cowan & Agol 2011, linear in T): ``T_nightside`` [K],
    ``dT_eq`` [K], ``log_10_eps`` (eps = tau_rad / tau_adv on the equator) free; ``Lam_jet`` [rad]
    (Gaussian jet half-width) fixed.
  * ``physics.sw_model: hp`` (Hammond & Pierrehumbert 2018, linear shallow water about a
    geostrophic Gaussian jet, ``physics.sw_nmax`` zonal wavenumbers, default 6): ``T_nightside``,
    ``dT_eq``, ``log_10_tau_rad`` [s] and ``U_over_c`` (jet speed / gravity-wave speed; keep its
    prior within [0, 1], the regime of the linearisation) free. Fixed planet values (``dist:
    delta``), which you must add to the YAML: ``P_rot`` [days], and the wave speed, either
    ``c_wave`` [m s^-1] directly or ``T_eq`` [K] and ``mu_wave`` [g mol^-1], giving
    c = N H = sqrt(``kappa_ad`` R T_eq / mu) (``kappa_ad`` optional, default 2/7). Optional:
    ``Lam_jet`` [rad] (jet half-width in latitude; default the equatorial deformation radius
    L_eq / a, e.g. ~31 deg for HD 209458b; fix it, e.g. from a GCM) and ``log_10_tau_drag`` [s]
    (default tau_rad). The planet radius is ``R_p``. Example::

      - {name: P_rot,   dist: delta, value: 3.5247, transform: identity, init: 3.5247}
      - {name: T_eq,    dist: delta, value: 1450,   transform: identity, init: 1450}
      - {name: mu_wave, dist: delta, value: 2.3,    transform: identity, init: 2.3}

  * In both, T = ``T_nightside`` + ``dT_eq`` x h, with h the response to the dayside forcing
    max(cos lat cos lon, 0); the hotspot moves east (to the evening limb) with eps, tau_rad and
    U_over_c. In ``hp`` the evening-morning contrast is not monotonic in tau_rad (it peaks near
    1e5 s for HD 209458b), and dT_eq, tau_rad and U_over_c are degenerate in transmission.
  * Physics parameters are untagged (no ``_joint``); offsets and the jitter keep their multi-D
    names (``offset_<group>_joint``, ``c_joint``). No ``T_iso`` parameter. Spectra and limb
    observations as in 1.5D (``data.obs`` or ``obs_east`` / ``obs_west``). The high-res output
    holds the field (``sw_T_grid``, ``sw_lat``, ``sw_lon``) and the zone temperatures (``sw_T_zone``).
  * Not combinable with ``contri_func``.

  Two-profile mode (``physics.T_field_mode: two_profile``; default ``isothermal`` as above), for
  either field type:

  * The field gives only the horizontal shape: h(lat, lon) = the field normalised to [0, 1] by its
    minimum and maximum on the sphere, averaged per zone. Every column mixes two full 1D reference
    atmospheres tagged ``_day`` (h = 1, the hottest point of the map) and ``_night`` (h = 0, the
    coldest): T(p) linear in h, log VMR log-linear, other per-column parameters linear
    (``trans_schemes.interp_columns``).
  * Any ``vert_Tp`` (``strat_rcb`` recommended: shared deep interior); parameters tagged ``_day`` /
    ``_night`` / ``_joint`` (or ``delta_<name>_night`` = night - day), in transit_1_5d_map, transit_2d and transit_3d. The shape parameters take
    ``_joint`` and lose the amplitudes: ``ca``: ``log_10_eps_joint``, ``Lam_jet_joint``; ``hp``:
    ``log_10_tau_rad_joint``, ``U_over_c_joint``, ``P_rot_joint``, ``R_p_joint`` and the wave
    speed (``c_wave_joint`` or ``T_eq_joint`` + ``mu_wave_joint``); ``spherical_harmonic``:
    optional ``dT_EW_joint``, ``dT_pole_joint``, ``dT_DNa_joint``, ``dT_xx_joint`` as ratios to
    dT_DN = 1 (no ``T_term`` / ``dT_DN``; no floor). The high-res output's ``sw_T_grid`` /
    ``sw_T_zone`` then hold h.
  * Example (isothermal references, shared chemistry and cloud)::

      - {name: log_10_eps_joint,  dist: uniform, low: -2, high: 1, transform: logit, init: -0.7}
      - {name: Lam_jet_joint,     dist: delta, value: 0.5, transform: identity, init: 0.5}
      - {name: T_iso_day,         dist: uniform, low: 500, high: 3000, transform: logit, init: 1900}
      - {name: delta_T_iso_night, dist: uniform, low: -1500, high: 0, transform: logit, init: -400}

  Weight maps (``physics.maps``, two-profile mode only): each mixed quantity can have its own smooth
  map w(lat, lon) in [0, 1] (1 = the ``_day`` reference, 0 = ``_night``), zone-averaged:

  * Keys: ``T`` (temperature profile), a species (its VMR profile, e.g. ``H2O``), a per-column
    parameter base name (e.g. ``log_10_p_top_slab``), ``default`` (everything else; default ``h``)
    and ``cloud``: the cloud amount, multiplying each column's cloud opacity (0 clear, 1 the full
    cloud of that column). Not combinable with ``iceberg_cloud``. Mixed VMRs are renormalised to
    sum to 1.
  * Map forms: ``h`` (the T_field shape); a number in [0, 1] (constant); ``{type: step, of: <map>,
    threshold: <name or number>, width: 0.05, side: below | above}`` = sigmoid((threshold - m) /
    width), the threshold a ``_joint`` parameter named without ``_joint``; ``{type: field, model:
    ca | hp | sh, prefix: <p>}`` = an independent normalised shape with its own ``_joint``
    parameters ``<p><name>`` (unprefixed ones as fallback); ``{type: one_minus, of: <map>}``.
  * Quenched chemistry: give the abundances ``_joint`` (no map needed). Example: clouds where the
    atmosphere is colder than a retrieved level of h::

      physics:
        T_field: shallow_water
        sw_model: hp
        T_field_mode: two_profile
        maps:
          cloud: {type: step, of: h, threshold: h_c, width: 0.05}
      params:
        - {name: h_c_joint, dist: uniform, low: 0, high: 1, transform: logit, init: 0.3}

  Spherical-harmonic temperature field (``physics.T_field: spherical_harmonic``; same module, zone
  grid and restrictions as the shallow-water field):

  * The north-south symmetric real harmonics up to l = 2, in a terminator-aligned Cartesian basis
    (x to the substellar point, y east = evening, z north; same space as the usual real Y_lm)::

      T = T_term + (dT_EW / 2) y - dT_pole (z^2 - 1/2) + (dT_DN / 2) x + (dT_DNa / 2) x y + dT_xx x^2

  * Parameters, all in K, untagged: ``T_term`` (ring-mean terminator T, required), ``dT_EW``
    (evening - morning at the equator), ``dT_pole`` (equator - pole on the terminator), ``dT_DN``
    (substellar - antistellar), ``dT_DNa`` (evening-minus-morning day-night gradient), ``dT_xx``
    (along-ray curvature); missing ones are 0. Transmission constrains ``T_term`` and ``dT_EW``
    best; the day-night terms enter only through the day / night slices (weak; fix ``dT_xx``).
    Use a symmetric ``dT_EW`` prior (e.g. U(-1000, 1000)) so as not to favour a hot evening.
  * Nesting: only ``T_term`` = 1D; + ``dT_EW`` = smooth 1.5D; + ``dT_pole`` = limb latitude
    structure (needs transit_3d, sw_n_phi >= 4); + ``dT_DN`` (``dT_DNa``) = 3D.
  * ``transit_1_5d_map`` (terminator band only): ``dT_EW`` and ``dT_pole`` are measured; the
    day-night terms enter only through the band average (weak).
  * Positivity: smooth floor T -> T_floor + s softplus((T - T_floor) / s) with
    ``physics.sh_T_floor`` (default 300 K; ``off`` to disable) and ``physics.sh_floor_softness``
    s (default 20 K). Where it is active the parameters lose their meaning (flat likelihood), so
    keep ``T_term`` - ``dT_DN`` / 2 etc. above the floor through the priors.
  * Evaluated exactly at the zone sub-samples (no grid). Helpers in ``exo_skryer/shallow_water.py``:
    ``sh_derived`` (limb, pole, sub- and antistellar T), ``sh_to_ylm`` (orthonormal real Y_lm) and
    ``sh_project_map`` (fit any T(lat, lon) map, e.g. CA, HP or a GCM, to the parameters).

  Condensation-limited clouds (``physics.cloud_condensate``, any rt_scheme with a ``vert_cloud`` /
  ``opac_cloud``):

  * ``physics.cloud_condensate: Mg2SiO4`` multiplies every column's cloud profile (``q_c`` and the
    cloud cover, so any vertical cloud and grey or Mie opacity) layer by layer by the stability
    sigmoid((T_cond(p) - T(p)) / ``physics.cond_width``) (default 20 K): the cloud survives only
    where the column is colder than the condensation curve. In multi-D this couples the cloud to
    each column's temperature (e.g. clouds vanish from a hot evening limb or dayside) with no
    extra free parameters.
  * Mg2SiO4: Visscher, Lodders & Fegley (2010), the virga expression and abundance:
    log10 p_vap [bar] = 14.88 - 32488 / T - 0.2 log10 p - 1.4 [M/H], vapour abundance
    3.063e-5 x 10^[M/H], so T_cond = 32488 / (19.394 - 1.2 log10 p[bar] - 2.4 [M/H]) (1675 K at
    1 bar, 1413 K at 1 mbar, solar). Identical to virga's ``condensation_t``.
  * Needs ``cond_MH`` (dex), the metallicity of the curve (``cond_MH_joint`` in multi-column
    models), e.g. ``{name: cond_MH, dist: delta, value: 0.0, transform: identity, init: 0.0}``.
  * Other species: add their coefficients to ``vert_cloud.CONDENSATES``.

  Iceberg clouds (``physics.iceberg_cloud: True``, any transit geometry):

  * Masks the column cloud in angle: the cloud sits in the azimuthal wedge starting at
    ``phi_0_cld`` [deg, clockwise from the north pole; evening limb at -90] and covering a
    fraction ``f_cld`` of the terminator, on the nightside of the zenith angle ``theta_0_cld``
    [deg]. Defaults ``f_cld = 1``, ``phi_0_cld = theta_0_cld = -90`` (cloud everywhere). Tagged
    geometries use ``_joint`` names (``f_cld_joint`` etc.).
  * The cloud itself is the usual ``vert_cloud`` / ``opac_cloud`` scheme, with its usual units, e.g.
    the default slab (``vert_cloud: slab``, ``opac_cloud: grey_profile``: ``log_10_p_top_slab``,
    ``log_10_dp_slab`` [bar], ``log_10_k_cld_grey`` [cm^2 g^-1]).
  * Alternatively the POSEIDON grey deck: ``log_10_k_cld`` [m^-1] at P >= ``10**log_10_p_cld`` [bar]
    (used for the POSEIDON benchmark; matches ``TRIDENT()`` exactly with its quadrature).
  * Cloud edges become extra sector and zone boundaries, so the cloud may break north-south
    symmetry. Each sector's clear and cloudy spectra share one gas slant optical depth; only the
    cloud term is added for the cloudy one. The theta_0 zone edge is folded into the path tensors,
    so the gas contraction runs over the columns only. Not combinable with ``f_cloud`` or ``contri_func``.

  Physical-unit field options (``exo_skryer/shallow_water.py``; ``T_field_mode: isothermal`` only, where
  every parameter is untagged, as in the example below):

  * ``physics.T_field: kelp`` (alias ``hml``): the Morris et al. (kelp) / Heng & Workman (2014) h_11 map,
    T = ``T_eq_irr`` (1 - ``A_B``)^(1/4) (1 + h_11). Parameters ``T_eq_irr`` [K] (fixed, or sampled with
    ``A_B`` left out), ``C_11``, ``hotspot_offset`` [deg, east > 0]; optional ``A_B`` (default 0),
    ``alpha_fluid`` (0.6) and ``omega_drag`` (4.5). Used by the canonical multi-D runs.
  * ``physics.T_field: sh_positive``: the l <= 1 SH dipole T = ``T_term`` + A cos(lat) cos(lon - ``hotspot_offset``),
    A = ``A_frac`` (``T_term`` - ``T_min``), positive by construction (``T_min`` default 300 K, no floor).
  * ``physics.sw_anchor`` (``ca`` / ``hp``, isothermal mode): ``nightside`` (default; ``T_nightside``,
    ``dT_eq``), ``terminator`` (``T_term`` + ``dT_eq`` (shape - its terminator-ring mean); no night floor
    needed) or ``irradiation`` (``T_eq_irr`` (1 - ``A_B``)^(1/4) [1 + ``C_sw`` (shape - its area mean)]).
  * ``physics.T_field_target``: the ``vert_Tp`` parameter the field sets per column: ``T_iso``
    (default; ``vert_Tp: isothermal``) or ``T_strat`` (``vert_Tp: strat_rcb``, with ``T_deep``,
    ``log_10_p_strat`` and ``log_10_p_rcb`` shared, so every column keeps the same deep adiabat).
  * ``physics.T_field_cloud: cold`` (default ``none``; both modes): cloud where the field T is below the cold-trap
    temperature ``T_c`` [K] (``T_c_joint`` in two_profile mode), a smooth step of width ``physics.T_field_cloud_width`` (default 25 K).
    Needs ``vert_cloud`` / ``opac_cloud``; not combinable with ``f_cloud``, ``physics.maps.cloud`` or
    ``physics.iceberg_cloud``.
  * ``physics.sh_fields``: per-column parameters given as SH fields in physical units, e.g.
    ``{log_10_p_top_slab: {prefix: cld_}, log_10_dp_slab: {prefix: dp_}, log_10_k_cld_grey: {prefix: kc_}}``.
    Each field takes the coefficients ``<prefix>term`` (required, the terminator mean),
    ``<prefix>dEW``, ``<prefix>dpole``, ``<prefix>dDN``, ``<prefix>dDNa``, ``<prefix>dxx`` (missing = 0;
    same basis as ``spherical_harmonic``), and every column takes the field's zone mean. Remove the
    parameter's own entries from ``params``. ``f_cloud`` as an SH field needs ``transit_1_5d_map``.

  Multiplicative anchor offsets (all tagged geometries): besides ``delta_<name>_<anchor>``
  (``<name>_<anchor> = <name>_<other> + delta``), ``frac_<name>_<anchor>`` gives
  ``<name>_<anchor> = <name>_<other> * frac``, e.g. ``frac_T_strat_night`` U(0, 1) keeps the night
  positive and cooler than the day.

  Example (canonical HD 209458b 3D run)::

      physics:
        vert_Tp: strat_rcb
        vert_cloud: slab
        opac_cloud: grey_profile
        rt_scheme: transit_3d
        T_field: kelp
        T_field_mode: isothermal
        T_field_target: T_strat
        sh_fields:
          log_10_p_top_slab: {prefix: cld_}
          log_10_dp_slab: {prefix: dp_}
          log_10_k_cld_grey: {prefix: kc_}
        sw_n_phi: 4
        sw_beta_dn: 80
        n_slice_dn: 8

  ``physics.sector_loop`` (multi-sector transit geometries): ``vmap`` (default) computes all
  sectors at once; ``map`` computes them one after another, using less memory.

  ``physics.rt_precision`` (all transit geometries): ``float32`` (default) or ``float64`` (also
  ``f32``/``f64``, ``single``/``double``, ``32``/``64``). To run everything in double precision, set

  .. code-block:: yaml

     physics:
       rt_precision: float64

  It sets the precision of the opacity sums and of the slant optical depth contraction (path
  tensor x vertical optical depth), the dominant radiative-transfer cost.

  * In ``float32``: the line (os), per-species ck (TRANS), Rayleigh and CIA opacity sums, the
    optics-grid cloud's wavelength interpolation, the per-column optical depths, the slant optical
    depths, exp(-tau) and the g-average. CIA cross sections (~1e-46 cm^5) are below the float32
    range, so the per-layer factor n_i n_j / rho is folded into the exponent (added in float64).
  * Always ``float64``: hydrostatics, ray geometry, the other cloud schemes (on-the-fly Mie needs
    it), RORR/PRAS mixing, the product over species, the area sums and the depths.
  * ``float32`` is faster and needs about half the memory; the contraction uses
    ``Precision.HIGHEST``, so GPUs do not drop to TF32.

``physics.rt_precision`` (emission)
  For ``emission_1d`` / ``emission_1_5d`` the default is ``float64``, unlike transit. ``float32`` (same
  aliases) runs the opacity sums, the Planck function and the solver in single precision; the
  atmosphere, chemistry, RORR/PRAS mixing, flux scaling and instrument binning stay in ``float64``.
  It is available for ``em_scheme`` ``eaa``, ``dda`` and ``sh4``; the other schemes raise an error.

``physics.emission_mode``
  Only relevant for ``physics.rt_scheme: emission_1d`` / ``emission_1_5d``.

  *Supported values*:

  * ``planet``: compute planet/star contrast (uses ``data.stellar`` if provided)
  * ``brown_dwarf`` (aliases: ``browndwarf``, ``bd``): no stellar flux required

``physics.em_scheme``
  Only relevant for ``physics.rt_scheme: emission_1d`` / ``emission_1_5d``.

  *Supported values*:

  * ``eaa`` / ``alpha_eaa`` (default): extended absorption approximation. Fastest;
    approximate scattering, less accurate at moderate-high single scattering albedo.
  * ``toon89`` / ``toon89_picaso``: Toon et al. (1989) two-stream method.
  * ``dda`` / ``4dda``: four-stream discrete ordinates adding method. Most accurate
    for multiple scattering (e.g. Mie clouds), at roughly Toon89 cost.
  * ``sh4``: four-stream spherical harmonics with source-function fluxes (Rooney et
    al. 2024). Lower boundary as ``eaa``/``dda``.
  * ``adding_doubling`` / ``ad``: adding-doubling (matrix operator) method with
    multiple scattering, 8 streams. On CPU the wavelengths are spread over one JAX device
    per CPU thread. Lower boundary as ``eaa``/``dda``.

  *Lower boundary*: all schemes treat the bottom of the grid (``p_bot``) as
  a reflecting boundary that emits the internal flux, so the net upward flux there
  equals :math:`F_{\rm int} = \pi B_\lambda(T_{\rm int})` for the given ``T_int``
  (``eaa`` and ``dda``: :math:`I_{\uparrow} = I_{\downarrow} + B_{\rm int}` in each
  stream; ``toon89``: :math:`F_{\uparrow} = F_{\downarrow} + \pi B_{\rm int}`). If
  ``T_int`` is not a parameter, :math:`B_{\rm int} = 0`. Where the atmosphere is
  optically thick above ``p_bot`` the boundary term does not reach the top of the
  atmosphere, and ``T_int`` affects the spectrum only through the T-p profile; it
  matters only where the column is still partly transparent at ``p_bot``. In that
  case the model grid is too shallow: increase ``p_bot`` (1000 bar is typical).

  .. note::
     ``toon89`` previously used a black surface at the bottom-level temperature
     and ignored ``T_int`` at the boundary (as in Exo-FMS). Spectra are unchanged
     wherever the bottom is opaque.

``physics.contri_func``
  Boolean. If true, the forward model also computes a contribution function and
  includes it in outputs when running the forward model directly.

``physics.refraction``
  Transmission-only refraction toggle.

  .. note::

     ``cutoff`` is temporarily unavailable while the transmission RT is being
     unified for 1D/1.5D/2D/3D geometries; only ``None`` is accepted for now.
     The description below applies once it is re-enabled.

  *Supported values*:

  * ``None``/``off``/``false``/``0``: disable
  * ``cutoff`` / ``refractive_cutoff`` / ``refraction_cutoff``: apply refractive cutoff

  If enabled, you must include a delta parameter ``a_sm`` (semi-major axis in AU)
  and provide Rayleigh data (``opac.ray``).

  The boundary is interpolated between layer midpoints, so the ray holding it
  is partly opaque; the cutoff moves smoothly with the atmosphere (finite
  gradients for gradient-based samplers).

``physics.cloud_dist``
  Static cloud size-distribution selector (not sampled).

  *Supported values*:

  * monodisperse: ``1`` / ``mono`` / ``monodisperse``
  * lognormal: ``2`` / ``lognormal`` / ``log-normal`` / ``log_normal`` / ``ln``

Cloud particle radius (``opac_cloud: optics_grid``)
  The radius comes from the parameters: ``log_10_cld_r_eff`` (effective radius) or ``log_10_cld_r``
  (median radius), constant with height unless ``cld_r_gamma`` is given:
  r = r_base (q_c / q_c,base)^gamma, following the condensate profile of the ``vert_cloud`` scheme above
  and below the base (needs ``log_10_q_c``). gamma = 0 is a constant radius, gamma = 1/3 a constant
  number of particles per gas mass. Radii outside the optics grid are clamped to its edges.

  .. code-block:: yaml

     physics:
       vert_cloud: f_sed_beta
       opac_cloud: optics_grid
       cloud_dist: log_normal

     params:
       - { name: log_10_cld_r_eff, dist: uniform, low: -1, high: 2, transform: logit, init: 0.5 }
       - { name: cld_r_gamma,      dist: uniform, low: -0.5, high: 1, transform: logit, init: 0.2 }


opac
====

The ``opac`` block controls the wavelength grid and which opacity tables are
loaded into registries.

``opac.wl_master``
  Master wavelength grid definition.

  *Supported values*:

  * string path to a wavelength file (``.txt`` or ``.npy``)
  * an explicit YAML array of wavelengths
  * omitted/``null``: fall back to ``obs['wl']``

``opac.full_grid``
  Boolean. If false (default), the code cuts the master grid to only wavelengths
  that fall within the observation bins. If true, it keeps the full master grid.

``opac.ck``
  Controls loading correlated-k tables. In most configs this is boolean:

  * ``true``: load correlated-k tables from ``opac.line`` (and use CK wavelength grid)
  * ``false``: load OS (opacity-sampling) tables from ``opac.line``

  Advanced: ``opac.ck`` can also be a list of ck-table entries instead of a bool
  (see ``exo_skryer/registry_ck.py``).

``opac.ck_mix``
  CK mixing rule used when ``opac.ck: true``.

  *Supported values* (case-insensitive): ``RORR`` (default), ``PRAS``, ``TRANS``.

  Notes:

  * ``RORR`` (random overlap with resorting and rebinning, Amundsen et al.
    2017) adds species one at a time: the n_g^2 overlap pairs are sorted by k
    and averaged over each g-bin of the quadrature (bin edges from the
    cumulative weights), which conserves the band-mean k exactly.
  * ``TRANS`` is only supported for transit radiative transfer
    (``transit_1d`` and ``transit_1_5d``).
  * ``transit_1_5d`` supports ``RORR`` and ``TRANS`` when using CK opacity, but
    does not currently support ``PRAS``.

``opac.T_interp``
  Interpolation of the line (OS and CK), CIA and H- tables along temperature.
  Pressure is always interpolated linearly in log P (the layer grid is fixed).

  *Supported values*:

  * ``pchip`` (default): monotone piecewise-cubic Hermite
    (SciPy ``PchipInterpolator`` slopes) in log T. The opacity is then C1 in
    temperature: no overshoot between grid nodes and no jump in the gradient
    at them, which helps gradient-based samplers (NUTS) and optimisers.
  * ``linear``: linear in log T.

``opac.cloud_interp``
  Interpolation of a precomputed cloud optics grid (``cloud: optics_grid``)
  in log10 r_g, sigma_g and log wavelength.

  *Supported values*:

  * ``pchip`` (default): monotone piecewise-cubic Hermite on
    every axis, in the same order (r_g, then sigma_g, then wavelength) as the
    ``cloud_quad: grid`` forward-profile path, so retrievals and forward
    profiles interpolate the grid identically. C1 in the radius and width, so
    their gradients are continuous at the grid nodes.
  * ``linear``: bilinear in (log10 r_g, sigma_g) and linear in log wavelength.

  Cloud n,k tables (``cloud_nk``) are interpolated onto the model wavelengths
  with PCHIP in log-log at load time.

``opac.line``
  List of line opacity entries. Each entry is a mapping (flow-style shown)::

    - {species: H2O, path: ../../opac_data/os/H2O_R20000.zarr.zip}

  Fields:

  * ``species``: absorber name (string; must match the table contents)
  * ``path``: table file path (relative to experiment dir or absolute)

  File formats:

  * CK: ``.zarr.zip``, ``.zarr``, ``.h5``, ``.hdf5``, ``.npz``
  * OS: ``.zarr.zip``, ``.zarr``, ``.npz``

``opac.ray``
  List of Rayleigh species entries. Each entry is typically::

    - {species: H2}

  Supported Rayleigh species names are defined in ``exo_skryer/registry_ray.py``.
  Common choices include: ``H2``, ``He``, ``H``, ``e-``, ``N2``, ``O2``, ``CO``,
  ``CO2``, ``CH4``, ``NH3``.

``opac.cia``
  List of CIA pair entries::

    - {species: H2-H2, path: ../../opac_data/cia/H2-H2_2011.zarr.zip}

  Notes:

  * Do not list ``H-`` here; H⁻ is handled under ``opac.special``.

``opac.special``
  Special opacity sources (currently only H⁻ continuum). Example::

    special:
      - {species: H-, bf: true, ff: false}

  Fields:

  * ``species``: currently must be ``H-``
  * ``bf``: enable bound-free table generation
  * ``ff``: enable free-free table generation

  If ``ff: true``, you must include both:

  * ``log_10_ne_over_ntot`` in ``params`` (proxy for electron fraction)
  * ``log_10_H_over_H2`` in ``params`` (to derive atomic H in constant-VMR modes)

  Backwards compatibility:

  * If ``opac.cia`` contains an entry with ``species: H-``, this enables H⁻ bound-free
    (and optional free-free via an ``ff`` flag), but this is deprecated.

``opac.cloud``
  Optional cloud refractive-index (n,k) table to cache on the model wavelength grid.
  Used by some cloud schemes (e.g. ``lxmie`` / ``madt_rayleigh``). Example::

    cloud:
      - {path: ../../opac_data/nk/silicate_nk.txt}

  The file format is documented in ``exo_skryer/registry_cloud.py``.

  With ``opac_cloud: file``, ``opac.cloud`` lists every species in the cloud
  file, each with its bulk density ``rho`` (g cm\ :sup:`-3`) and, for
  ``cloud_method: lxmie`` or ``madt``, its n,k ``path``. With ``f18`` an entry
  may set its own ``Q0``, ``Q1``, ``a``::

    cloud:
      - {species: Mg2SiO4, path: ../../nk_data/Mg2SiO4_amorph.txt, rho: 3.27}
      - {species: Fe,      path: ../../nk_data/Fe.txt,             rho: 7.87}


profile
=======

User-supplied atmospheric profiles, used by the ``file`` options of
``physics.vert_Tp``, ``vert_mu``, ``vert_chem``, ``vert_cloud`` and
``opac_cloud``. Each option is independent, e.g. a file T-p with
``vert_chem: fastchem_grid_jax``, or file clouds on an analytic T-p.

All files are whitespace-separated text with a header line naming the columns
(it may start with ``#``; other ``#`` lines are comments), pressure in bar, rows
in any order. Profiles are interpolated onto the model layers in log p with
monotone cubic (PCHIP) interpolation (VMRs and q_c in log value, zeros kept;
the per-gram cloud k_ext, single-scattering albedo and g likewise, so the
albedo stays in [0, 1]). Beyond a file's
pressure range the VMRs keep their end values; clouds are zero there.

``profile.tp_file``
  T-p-mu-Kzz profile, one row per layer::

    p_bar      T_K       mu_amu    Kzz_cm2s
    1.0e-6     850.0     2.33      1.0e10

  ``mu_amu`` (mean molecular weight, g mol\ :sup:`-1`) and ``Kzz_cm2s`` (eddy
  diffusion, cm\ :sup:`2` s\ :sup:`-1`) are optional. With ``vert_Tp: file``
  the file's pressures are the model layers; levels are placed at the
  geometric means between layers (the two end levels half a layer beyond the
  end layers in log p), with temperatures from a monotone cubic (PCHIP) in
  log p, extrapolated linearly at the two end levels. Emission at short
  wavelengths (the Wien tail) is sensitive to these level temperatures: a
  profile given only at layers gives spectra within ~1% there of the same
  analytic profile evaluated at the exact levels. ``mu_amu`` is used
  with ``vert_mu: file``. ``Kzz_cm2s`` is passed to ``quench_approx`` in place
  of ``log_10_Kzz``.

``profile.vmr_file``
  Volume mixing ratios, one row per layer::

    p_bar      H2O       CO        CH4       NH3

  Every opacity species needs a column. Without ``H2``/``He`` columns the
  remainder ``1 - sum(VMR)`` is filled with H2 + He at the solar ratio, as
  ``constant_vmr`` does.

``profile.cloud_file``
  Condensate clouds in long format, one row per layer and species::

    p_bar      species    q_c        reff_um   sigma
    1.0e-2     Mg2SiO4    1.2e-6     0.85      2.0
    1.0e-2     Fe         3.0e-7     1.40      2.0

  ``q_c`` is the condensate mass per mass of gas, ``reff_um`` the effective
  radius (µm) and ``sigma`` the lognormal geometric width (optional, default
  ``profile.cloud_sigma``). A species absent at a pressure has no condensate
  there. The optical properties are computed once at setup; species are
  combined by summing extinction and taking scattering-weighted single
  scattering albedo and asymmetry.

``profile.cloud_method``
  ``lxmie`` (default; Lorenz-Mie), ``madt`` (Rayleigh + MADT blend) or
  ``f18`` (Fisher & Heng 2018, coefficients from ``profile.f18``).

``profile.cloud_dist``
  ``lognormal`` (default; r_g = r_eff exp(-2.5 ln\ :sup:`2` sigma)) or
  ``mono`` (single radius r_eff).

``profile.cloud_sigma``
  Width used where the cloud file has no ``sigma`` column (default 2.0).

``profile.cloud_nr``
  Radii in the log-radius efficiency table (default 400). For
  ``lognormal`` the size integral is a quadrature over these table radii,
  which resolves the Mie ripples at large size parameter much better than the
  41 fixed nodes of the ``lxmie``/``madt_rayleigh`` schemes (at 400 radii,
  within ~0.3% of a converged integral; 800 gives ~1e-4). The table is
  computed once at setup; LX-MIE costs about 26 s per species at 1154
  wavelengths with 400 radii, scaling with the number of wavelengths. For
  ``mono`` the efficiencies are computed at each layer's radius exactly.

``profile.cloud_quad``
  Lognormal size integral: ``table`` (default; quadrature over the ``cloud_nr``
  table radii shared by all layers), ``grid`` (a precomputed lognormal-averaged
  optics grid, the ``grid`` path in the species' ``opac.cloud`` entry,
  interpolated per layer with monotone cubic PCHIP in log10 r_g, sigma_g and log
  wavelength; sizes and widths outside the grid are clamped to its edges) or ``trapz`` (the gCMCRT scheme: per layer a
  transformed trapezoid over z in [-5, 5] with ``cloud_nz`` points, Mie
  efficiencies computed exactly at each node radius). ``trapz`` costs
  ``cloud_nz`` Mie radii per cloudy layer, against ``cloud_nr`` in total for
  ``table``.

``profile.cloud_nz``
  Points per layer for ``cloud_quad: trapz`` (default 101, as in the gCMCRT
  examples).

``profile.f18``
  ``{Q0, Q1, a}`` for ``cloud_method: f18`` (default ``{Q0: 20.0, Q1: 1.0, a: 4.0}``).

Example::

  physics:
    vert_Tp: file
    vert_mu: file
    vert_chem: file
    vert_cloud: file
    opac_cloud: file

  profile:
    tp_file: ../../profiles/my_bd_TpmuKzz.txt
    vmr_file: ../../profiles/my_bd_vmr.txt
    cloud_file: ../../profiles/my_bd_clouds.txt
    cloud_method: lxmie
    cloud_dist: lognormal


params
======

``params`` is a list of parameter definitions. Each element is typically written
in flow style::

  - { name: log_10_g, dist: uniform, low: 2.5, high: 3.5, transform: logit, init: 3.0 }

Common fields
-------------

``name`` (required)
  Parameter name (string). Names are passed directly into the forward model as
  keys in the ``params`` dict.

``dist`` (required)
  Prior / parameter type. Supported values depend on ``sampling.engine``:

  * Common across engines: ``uniform``, ``delta``
  * Some engines also support: ``normal``/``gaussian``, ``lognormal``,
    ``log_uniform``, ``beta``, ``gamma``

``low``, ``high``
  Bounds for uniform-like priors.

``mu``, ``sigma``
  Mean and stddev for normal/lognormal priors (engine-dependent).

``value``
  Used when ``dist: delta`` (fixed parameter). If ``value`` is not provided,
  some code paths fall back to ``init``.

``transform``
  Sampler-space transform hint. Supported values in this codebase are:
  ``identity`` and ``logit`` (and ``log`` for NUTS with ``log_uniform``).

  Notes:

  * Nested samplers treat transforms differently: e.g. Dynesty ignores
    ``transform`` for ``uniform`` because it already samples on a unit cube.
  * JAXNS / BlackJAX NS can use ``transform: logit`` to sample in an unconstrained
    latent space while preserving a uniform prior in physical space.

``init``
  Initial value (used for some sampler initialisation / warmup).

Special parameter conventions
-----------------------------

``log_10_f_<species>`` / ``clr_<species>``
  Abundance parameters used by constant chemistry schemes.

``log_10_H_over_H2``
  Only needed when atomic H must be present (CIA pairs with H, or H⁻ free-free).

``log_10_ne_over_ntot``
  Required for H⁻ free-free special opacity.

``offset_<group>``
  Optional additive offset applied to observed ``y`` for each offset group in the
  obs file. Units are **ppm** (internally divided by 1e6 to become fractional).

  Add ``marginalise: true`` (or ``analytic``) to integrate the offset out of the
  likelihood instead of sampling it: the Gaussian integral over a ``uniform`` or
  ``normal`` prior is done in closed form, so the sampler explores fewer
  dimensions and the evidence is unchanged. ``marginalise: numerical`` does the
  same on a grid (``marginalise_n`` points, default 512) as a cross-check. All
  integrated-out offsets must use the same method. After sampling, each offset
  is drawn from its conditional posterior for every posterior sample and written
  to the outputs like a sampled parameter. This is the recommended setting, and
  the example setups in ``experiments/`` use it for every offset with a prior;
  offsets fixed with ``dist: delta`` (the reference instrument) stay fixed.

``c``
  Optional jitter parameter used in the Gaussian likelihood (log10 of sigma_jit).
  If omitted from YAML entirely, several samplers inject a silent default
  ``c = -99`` (effectively no jitter).

  ``jitter_model`` selects the noise model:

  * ``additive`` (default): ``s_i^2 = dy_i^2 + 10^(2c)`` (Line et al. 2015).
  * ``multiplicative``: ``s_i^2 = (10^c dy_i)^2``, every error bar scaled by
    ``10^c`` (Ruffio et al. 2019). Only with ``marginalise: true``.

  ``marginalise: true`` integrates ``c`` out of the likelihood over its prior on
  a grid (``marginalise_n`` points, default 1024; ``uniform`` or ``gaussian``
  prior) instead of sampling it. The model does not depend on ``c``, so this
  costs almost nothing, leaves the evidence unchanged, and removes the curved
  (parameters, ``c``) ridge on which samplers such as nautilus can stall. After
  sampling, ``c`` is drawn from p(c | parameters, data) for every posterior
  sample; ``evidence.json`` also reports ``c_bestfit`` and the joint maximum
  ``max_log_likelihood``. Works with every engine, also together with
  integrated-out offsets. This is the recommended setting, and the example
  setups in ``experiments/`` that fit ``c`` use it.

  .. code-block:: yaml

     params:
       # additive jitter (default noise model), integrated out
       - { name: c, dist: uniform, low: -15, high: -6, transform: logit, init: -10, marginalise: true }
       # or error bars scaled by 10^c (multiplicative; marginalised only)
       # - { name: c, dist: uniform, low: -1, high: 1.5, transform: logit, init: 0.1,
       #     marginalise: true, jitter_model: multiplicative }
       - { name: offset_NRS1, dist: delta, value: 0, transform: identity }   # reference instrument
       - { name: offset_NRS2, dist: uniform, low: -500, high: 500, transform: logit, init: 0,
           marginalise: true }


sampling
========

``sampling.engine``
  Selects the sampling engine.

  *Supported values*:

  * ``dynesty``
  * ``jaxns``
  * ``blackjax_ns``
  * ``ultranest``
  * ``nautilus``
  * ``pymultinest``
  * ``nessai``
  * ``blackjax_smc``
  * ``pocomc``
  * ``nuts`` (MCMC; requires ``sampling.nuts.backend``)

``sampling.nuts.backend``
  Only used when ``sampling.engine: nuts``.

  *Supported values*: ``numpyro`` or ``blackjax``.

Engine blocks
-------------

The remaining keys under ``sampling`` are engine-specific configuration blocks.
Fields not listed here may be ignored.

``sampling.dynesty``
  Common fields: ``nlive, bound, sample, dlogz, maxiter, maxcall, bootstrap, enlarge,
  update_interval, dynamic, print_progress, seed``.

``sampling.jaxns``
  Common fields: ``max_samples, num_live_points, s, k, c, allocation_target, replacement_width,
  checkpoint_dir, checkpoint_cadence, verbose, posterior_samples, seed``.

  ``allocation_target`` is ``uniform`` (default), ``evidence_improving`` or ``posterior_improving``.
  ``posterior_improving`` reaches an ESS target with fewer likelihood calls but gives a looser
  ``logZ``, so avoid it for model comparison. ``replacement_width`` is the number of chains run in
  parallel and defaults to ``10 * D``. ``max_samples`` is a hard limit, so a run can stop before its
  termination targets are met; the driver prints a warning if it does.

  A relative ``checkpoint_dir`` is taken from the experiment directory. A run resumes automatically
  from any checkpoint found there, and that checkpoint's state takes precedence over the YAML, so
  use a new directory for a new configuration. Timed saves, at most every ``checkpoint_cadence``
  seconds (default 3600), happen only at the end of a pass. To save part-way through a pass, send
  ``SIGINT``; ``SIGTERM`` does not save.

  Optional nested block: ``sampling.jaxns.termination`` with fields
  ``ess, evidence_uncert, dlogZ, max_samples, max_num_likelihood_evaluations``.

``sampling.blackjax_ns``
  Common fields: ``num_live_points, num_inner_steps, num_delete, batch_size, dlogz_stop,
  posterior_samples, seed, jit``. ``dlogz_stop`` is ``log(1 + Z_live / Z)``, as ``dlogz`` is
  for dynesty. ``batch_size`` (default 32) is how many particles are evaluated together. It
  sets peak memory and speed but not the result, so raise it until memory runs out;
  ``0`` evaluates all of them at once.

``sampling.ultranest``
  Common fields: ``num_live_points, min_num_live_points, dlogz, max_iters, verbose, show_status``.

``sampling.pymultinest``
  Common fields: ``n_live_points, evidence_tolerance, sampling_efficiency, n_iter_before_update,
  null_log_evidence, max_modes, mode_tolerance, seed, verbose, resume, importance_nested_sampling,
  multimodal, const_efficiency_mode``.

``sampling.nautilus``
  Common fields: ``n_live, n_update, split_threshold, n_networks, n_batch, n_like_new_bound, seed,
  filepath, resume, f_live, n_shell, n_eff, n_like_max, discard_exploration, timeout,
  equal_weight, verbose``.

``sampling.nessai``
  Common fields: ``nlive, stopping, seed, max_iteration, output, resume, checkpointing,
  checkpoint_interval, pytorch_threads, plot, log_level``. ``stopping`` is a ``dlogZ``
  criterion. Unbounded priors are truncated at 6 sigma. Set ``resume: true`` to continue
  a run from the checkpoint in ``output``.

``sampling.blackjax_smc``
  Common fields: ``num_particles, num_mcmc_steps, target_ess, max_iterations, batch_size,
  posterior_samples, seed, resume, checkpoint, checkpoint_interval``. This is persistent
  sampling with a random-walk kernel, so it needs no gradients. ``target_ess`` is a multiple
  of ``num_particles``, measured over all kept particles. The reported ``logZ_err`` only
  covers importance-weight scatter and is a lower limit, so repeat seeds for a full error.
  ``batch_size`` (default 32) works as for ``blackjax_ns``.

``sampling.pocomc``
  Common fields: ``n_effective, n_active, n_total, n_evidence, batch_size, posterior_samples,
  seed, output, resume, save_every, pytorch_threads, progress``. The likelihood is evaluated
  in batches of ``batch_size`` (default 32; ``null`` means ``n_active``). Set ``resume: true``
  to continue from the newest state file in ``output``.

``sampling.nuts``
  Common fields: ``backend, warmup, draws, seed, chains``.
  NumPyro only: ``forward_mode`` (default ``false``) selects forward-mode
  differentiation. Reverse mode is several times faster at typical parameter
  counts.
  Note: the current BlackJAX NUTS driver supports ``chains: 1`` only.


runtime
=======

``runtime.platform``
  *Supported values*: ``cpu``, ``gpu``, ``cuda``, or ``rocm``.
  ``gpu`` is retained as an alias for ``cuda``. Select ``rocm`` explicitly for
  an AMD GPU or APU.

``runtime.cuda_visible_devices``
  Only used with ``runtime.platform: gpu`` or ``cuda``. String like ``"0"`` or
  ``"0,1"``.

``runtime.rocm_visible_devices``
  Only used with ``runtime.platform: rocm``. String like ``"0"`` or ``"0,1"``;
  exported as ``ROCR_VISIBLE_DEVICES`` on Linux.

``runtime.preallocate`` / ``runtime.mem_fraction``
  Optional accelerator memory controls. Preallocation defaults to ``false`` and
  the memory fraction defaults to ``0.75`` for CUDA and ROCm. A lower fraction
  can be useful on an APU because system memory is shared with the CPU.
  The ``false`` default is set as soon as ``exo_skryer`` is imported, so it also
  holds for scripts that import Exo Skryer modules before the runtime is
  configured (otherwise JAX would reserve 75% of the GPU up front). An exported
  ``XLA_PYTHON_CLIENT_PREALLOCATE`` takes precedence over the YAML value.

``runtime.threads``
  Only used when ``runtime.platform: cpu``. Restricts the process to this many CPU
  cores (CPU affinity, which also sizes XLA's thread pool). Processes sharing a
  node under MPI/Slurm take consecutive blocks of cores by local rank. Affinity is
  Linux-only: on macOS and Windows it cannot be enforced, a warning is printed and
  JAX uses every core. ``jax_threads`` is a legacy alias.

``runtime.tf_gpu_allocator``
  Optional string. If set, exported as ``TF_GPU_ALLOCATOR`` when on GPU.

``runtime.log_compiles``
  Optional boolean, default ``true``. Prints one line when a JIT compilation starts and
  one with its duration (trace, lowering and XLA time) when it finishes, e.g.
  ``[compile] 10:45:11 jit(_loglike_jax) compiled in 184.2 s (...)``. The likelihood and
  forward-model programs are always shown; other compilations only if they take longer
  than 1 s. A total is printed after sampling. Set ``false`` to turn it off.

.. note::
   On CUDA, Exo Skryer appends ``--xla_gpu_graph_min_graph_size=2`` to
   ``XLA_FLAGS`` (alongside its other XLA GPU flags), so short sequences of
   kernels are captured into CUDA graphs and launched together. This reduces
   kernel-launch overhead in the forward model. A value you have already set in
   ``XLA_FLAGS`` is kept.
