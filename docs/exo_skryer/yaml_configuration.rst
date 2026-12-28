******************
YAML configuration
******************

One YAML file sets the data, physics, opacities, parameters and sampler of a retrieval.

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Block
     - Content
   * - ``data``
     - input files
   * - ``physics``
     - schemes and geometry
   * - ``opac``
     - wavelength grid and opacity tables
   * - ``params``
     - fixed and sampled parameters
   * - ``sampling``
     - sampler and its options
   * - ``runtime``
     - CPU or GPU
   * - ``profile``
     - T-p, VMR and cloud profiles from files, optional
   * - ``fastchem_grid_jax``, ``chemulator``, ``easychem_jax``, ``atmodeller``, ``quench_approx``
     - options of the chemistry scheme, see :doc:`vert_chem`

- Paths are relative to the YAML file, or absolute.
- Use ``null`` or ``None`` for no value.
- Scheme names are not case sensitive. Older names of the schemes still work.

Example
=======

.. code-block:: yaml

   data:
     obs: ../../obs_data/my_planet.txt

   physics:
     nlay: 99
     vert_Tp: guillot
     vert_alt: p_ref
     vert_chem: constant_vmr
     vert_mu: dynamic
     vert_cloud: none

     opac_line: ck
     opac_ray: ck
     opac_cia: ck
     opac_cloud: none
     opac_special: none

     rt_scheme: transit_1d

   opac:
     wl_master: ../../opac_data/ck/wl_ck_R1000.txt
     full_grid: false
     ck: true
     ck_mix: RORR
     line:
       - {species: H2O, path: ../../opac_data/ck/H2O_ck_R1000.zarr.zip}
     ray:
       - {species: H2}
       - {species: He}
     cia:
       - {species: H2-H2, path: ../../opac_data/cia/H2-H2_2011.zarr.zip}
       - {species: H2-He, path: ../../opac_data/cia/H2-He_2011.zarr.zip}

   params:
     - { name: R_s, dist: delta, value: 1.0, transform: identity, init: 1.0 }
     - { name: R_p, dist: uniform, low: 0.8, high: 1.5, transform: logit, init: 1.0 }
     # ...

   sampling:
     engine: dynesty
     dynesty: {nlive: 1000, dlogz: 0.1}

   runtime:
     platform: cpu
     threads: 1

data
====

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Option
     - Content
   * - ``obs``
     - observed spectrum, see :doc:`preparing_obs_data`
   * - ``obs_east``, ``obs_west``
     - evening and morning limb spectra, as half-annulus depths
   * - ``obs_cov``
     - covariance matrix of the data, see below
   * - ``stellar``
     - stellar spectrum for planets in emission, with wavelength [um] and flux
   * - ``nasa9``
     - folder with NASA-9 coefficients, for ``rate_ce`` and ``easychem_jax``

``obs_cov`` is an N x N matrix in the order and units squared of the data, for limb spectra first the rows of
``obs_east``, then those of ``obs_west``. It can be ``.npy``, FITS or text.

- The likelihood is then a multivariate Gaussian, and the errors in the data file are replaced by the square root of the
  diagonal.
- ``c`` is added to the diagonal, or scales the matrix if it is multiplicative.
- A covariance of full limb depths has to be multiplied by 1/4.
- It cannot connect two instruments with different integrated out offsets.

physics
=======

Schemes
-------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Option
     - Values
   * - ``nlay``
     - number of layers, 99 if not given
   * - ``vert_Tp``
     - ``isothermal``, ``barstow``, ``strat_rcb``, ``milne``, ``modified_milne``, ``guillot``, ``modified_guillot``,
       ``line``, ``picket_fence``, ``mands``, ``file``. See :doc:`vert_Tp`
   * - ``vert_alt``
     - ``hypsometric``, ``variable_g``, ``p_ref``. See :doc:`vert_alt`
   * - ``vert_chem``
     - ``constant_vmr``, ``constant_vmr_clr``, ``fastchem_grid_jax``, ``ce``, ``chemulator``, ``rate_ce``,
       ``easychem_jax``, ``atmodeller``, ``quench_approx``, ``file``. See :doc:`vert_chem`
   * - ``co_convention``
     - ``o_fixed`` (default), ``co_total``. Meaning of [M/H] and C/O, see :doc:`vert_chem`
   * - ``vert_mu``
     - ``auto``, ``constant``, ``dynamic``, ``file``. See :doc:`vert_mu`
   * - ``vert_cloud``
     - ``none``, ``constant``, ``slab``, ``f_sed``, ``f_sed_beta``, ``file``. See :doc:`vert_cloud`
   * - ``opac_line``
     - ``none``, ``os`` (opacity sampling), ``ck`` (correlated-k)
   * - ``opac_ray``, ``opac_cia``
     - ``none``, ``os``, ``ck``. The two methods are the same
   * - ``opac_special``
     - ``none``, ``on``. Opacity of H\ :sup:`-`, see :doc:`opacity_special`
   * - ``opac_cloud``
     - ``none``, ``grey_const``, ``grey_profile``, ``grey_qc``, ``powerlaw``, ``deck``, ``haze``, ``deck_haze``,
       ``prt_deck_powerlaw``, ``f18``, ``f18_skew``, ``direct_nk``, ``nk_f18_blend``, ``madt_rayleigh``, ``lxmie``,
       ``optics_grid``, ``file``. See :doc:`opacity_cloud`
   * - ``cloud_dist``
     - ``mono``, ``lognormal``. Particle size distribution
   * - ``rt_scheme``
     - ``transit_1d``, ``transit_1_5d``, ``transit_1_5d_map``, ``transit_2d``, ``transit_3d``, ``emission_1d``,
       ``emission_1_5d``. See below
   * - ``emission_mode``
     - ``planet``, ``brown_dwarf``. See :doc:`RT_em`
   * - ``em_scheme``
     - ``eaa`` (default), ``toon89``, ``dda`` (recommended), ``sh4``, ``adding_doubling``. See :doc:`RT_em`
   * - ``rt_precision``
     - ``float32``, ``float64`` (recommended). See below
   * - ``sector_loop``
     - ``vmap`` (default), ``map``. ``map`` calculates the sectors one after another, with less memory
   * - ``contri_func``
     - ``true`` also calculates the contribution function. ``transit_1d`` and emission only, not with ``TRANS``
   * - ``refraction``
     - ``none``. The refractive cutoff is not available at the moment

Any scheme can also be your own function, ``mypackage.module:function``.

Precision
---------

``rt_precision`` sets the precision of the opacities, optical depths and radiative transfer. ``float64`` is
recommended for transmission and emission. ``float32`` needs about half the memory and is faster on a CPU. The
altitude, ray geometry, chemistry, ``RORR`` and ``PRAS`` mixing and likelihood are always in ``float64``.

- Transmission: ``float32`` is the default, set ``rt_precision: float64`` for the recommended precision.
- Emission: ``float64`` is the default. ``float32`` is available for ``eaa``, ``dda`` and ``sh4``.

Mass instead of gravity
-----------------------

In 1D, the planet mass ``M_p`` [M\ :sub:`jup`] can replace one parameter:

- ``M_p`` and ``R_p``: the gravity is :math:`G M_{\rm p} / R_{\rm p}^{2}`
- ``M_p`` and ``log_10_g``: the radius is :math:`\sqrt{G M_{\rm p} / g}`

Models with several columns
===========================

.. list-table::
   :header-rows: 1
   :widths: 20 44 36

   * - ``rt_scheme``
     - Columns
     - Parameter tags
   * - ``transit_1_5d``
     - evening and morning limb
     - ``_joint``, ``_east``, ``_west``
   * - ``transit_1_5d_map``
     - one for each limb, from a temperature map
     - depends on ``T_field_mode``
   * - ``transit_2d``
     - each limb cut along the ray, from day to night
     - depends on ``T_field_mode``
   * - ``transit_3d``
     - as ``transit_2d``, with latitude bins
     - depends on ``T_field_mode``
   * - ``emission_1_5d``
     - two regions, mixed with ``f_area_joint``
     - ``_joint``, ``_c1``, ``_c2``

- ``_joint`` parameters are the same in all columns.
- ``delta_<name>_<tag>`` is added to the value of the other column, ``frac_<name>_<tag>`` multiplies it. E.g.
  ``delta_T_iso_west`` is the morning minus evening temperature.
- The error inflation and offsets are ``c_joint`` and ``offset_<group>_joint``.
- Transmission models are compared with ``obs_east`` and ``obs_west``, or their sum with ``obs``.
- ``M_p``, ``contri_func`` and ``ck_mix: PRAS`` cannot be used with several columns in transmission.

Temperature maps
----------------

``transit_1_5d_map``, ``transit_2d`` and ``transit_3d`` take the temperature of each column from a map in latitude and
longitude, set with ``physics.T_field``. Longitude 0 is the substellar point and east is the evening side.

.. list-table::
   :header-rows: 1
   :widths: 20 45 35

   * - ``T_field``
     - Map
     - Parameters
   * - ``kelp`` (default)
     - map of Morris et al. and Heng & Workman (2014)
     - ``T_eq_irr`` [K], ``C_11``, ``hotspot_offset`` [deg], optional ``A_B``, ``alpha_fluid``, ``omega_drag``
   * - ``shallow_water``
     - ``sw_model: ca``, Cowan & Agol (2011)
     - ``T_nightside`` [K], ``dT_eq`` [K], ``log_10_eps``, ``Lam_jet`` [rad]
   * - ``shallow_water``
     - ``sw_model: hp``, Hammond & Pierrehumbert (2018)
     - ``T_nightside``, ``dT_eq``, ``log_10_tau_rad`` [s], ``U_over_c``, ``P_rot`` [days], ``R_p``, and the wave speed.
       Optional ``Lam_jet``, ``log_10_tau_drag`` [s]
   * - ``spherical_harmonic``
     - harmonics up to l = 2
     - ``T_term``, optional ``dT_EW``, ``dT_pole``, ``dT_DN``, ``dT_DNa``, ``dT_xx``, all in K
   * - ``sh_positive``
     - harmonics up to l = 1, always positive
     - ``T_term``, ``A_frac``, ``hotspot_offset``, optional ``T_min`` (300 K)

``kelp``:

.. math::

   T = T_{\rm eq,irr} (1 - A_{\rm B})^{1/4} (1 + h_{11})

with defaults ``A_B`` = 0, ``alpha_fluid`` = 0.6 and ``omega_drag`` = 4.5.

``shallow_water``:

.. math::

   T = T_{\rm nightside} + \Delta T_{\rm eq} h

where :math:`h` is the response to the heating of the dayside. ``eps`` is the ratio of the radiative and advective
timescales. For ``hp`` the wave speed is ``c_wave`` [m s\ :sup:`-1`], or follows from ``T_eq`` [K], ``mu_wave`` [g
mol\ :sup:`-1`] and ``kappa_ad`` (2/7). Keep the prior of ``U_over_c`` between 0 and 1, where the linear theory is
valid. ``physics.sw_anchor`` changes the reference temperature:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - ``sw_anchor``
     - Temperature
   * - ``nightside``
     - as above (default)
   * - ``terminator``
     - ``T_term`` is the mean of the terminator, with ``dT_eq`` around it
   * - ``irradiation``
     - ``T_eq_irr`` (1 - ``A_B``)\ :sup:`1/4` is the mean of the planet, with the relative amplitude ``C_sw``

``spherical_harmonic``, with x to the substellar point, y to the evening limb and z to the north pole:

.. math::

   T = T_{\rm term} + \frac{\Delta T_{\rm EW}}{2} y - \Delta T_{\rm pole} \left(z^{2} - \frac{1}{2}\right)
   + \frac{\Delta T_{\rm DN}}{2} x + \frac{\Delta T_{\rm DNa}}{2} x y + \Delta T_{\rm xx} x^{2}

``dT_EW`` is evening minus morning, ``dT_pole`` equator minus pole on the terminator, and ``dT_DN`` substellar minus
antistellar. Transmission constrains ``T_term`` and ``dT_EW`` best. Temperatures are limited smoothly at ``sh_T_floor``,
keep the priors above it.

.. list-table:: Options of the maps
   :header-rows: 1
   :widths: 25 20 55

   * - Option
     - Default
     - Meaning
   * - ``T_field_mode``
     - ``isothermal``
     - ``isothermal`` or ``two_profile``, see below
   * - ``T_field_target``
     - ``T_iso``
     - parameter set by the map: ``T_iso`` with ``vert_Tp: isothermal``, ``T_strat`` with ``strat_rcb``
   * - ``sw_n_phi``
     - 2, or 4 in 3D
     - sectors around the northern half of the terminator, must be even. 2 is one latitude bin per limb. In
       ``transit_1_5d_map`` they are averaged
   * - ``n_slice_dn``
     - 8
     - slices along the ray, next to one day and one night slice
   * - ``sw_beta_dn``
     - 80
     - width of the slices around the terminator [deg]. 40 in ``transit_1_5d_map``, where it is the band of the average
   * - ``sw_n_sub``
     - 3
     - points for the average of the map in each zone and direction
   * - ``sw_nlat``, ``sw_nlon``
     - 61, 64
     - grid of the shallow water map
   * - ``sw_nmax``
     - 6
     - zonal wavenumbers of ``hp``
   * - ``sh_T_floor``
     - 300
     - lowest temperature [K], ``off`` for none
   * - ``sh_floor_softness``
     - 20
     - smoothing of the floor [K]
   * - ``limb_band_deg``
     - 20
     - band for the limb averages in the output [deg]. The spectrum does not depend on it
   * - ``T_field_cloud``
     - ``none``
     - ``cold`` has cloud only where the map is colder than the parameter ``T_c`` [K]
   * - ``T_field_cloud_width``
     - 25
     - smoothing of that edge [K]

With ``T_field_mode: isothermal`` the parameters have no tags, apart from ``c_joint`` and ``offset_<group>_joint``.

``physics.sh_fields`` gives any other parameter its own map, with the coefficients ``<prefix>term`` (the mean of the
terminator), ``<prefix>dEW``, ``<prefix>dpole``, ``<prefix>dDN``, ``<prefix>dDNa`` and ``<prefix>dxx``. Remove the
parameter itself from ``params``. An example in 3D:

.. code-block:: yaml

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

Two profiles
------------

With ``T_field_mode: two_profile`` each column is a mix of two 1D atmospheres, ``_day`` and ``_night``. The map only
gives the weight: 1 at its hottest point and 0 at its coldest. Temperatures are mixed linearly, VMRs in log.

- Parameters have the tags ``_day``, ``_night`` or ``_joint``, or ``delta_<name>_night``.
- The parameters of the map are ``_joint``. The amplitudes ``T_nightside``, ``dT_eq``, ``T_term`` and ``dT_DN`` are not
  used, and the other ``dT`` are relative to ``dT_DN`` = 1.
- ``strat_rcb`` is recommended, as both profiles share the deep atmosphere.

.. code-block:: yaml

   params:
     - { name: log_10_eps_joint, dist: uniform, low: -2, high: 1, transform: logit, init: -0.7 }
     - { name: Lam_jet_joint, dist: delta, value: 0.5, transform: identity, init: 0.5 }
     - { name: T_iso_day, dist: uniform, low: 500, high: 3000, transform: logit, init: 1900 }
     - { name: delta_T_iso_night, dist: uniform, low: -1500, high: 0, transform: logit, init: -400 }

``physics.maps`` gives a quantity its own weight. The keys are ``T``, a species, a parameter without tag, ``cloud`` for
the amount of cloud, and ``default`` for everything else:

.. list-table::
   :header-rows: 1
   :widths: 48 52

   * - Weight
     - Meaning
   * - ``h``
     - the map of ``T_field`` (default)
   * - a number from 0 to 1
     - constant
   * - ``{type: step, of: h, threshold: h_c, width: 0.05, side: below}``
     - 1 where the map is below the threshold, or ``above``. The threshold is a number or a ``_joint`` parameter
   * - ``{type: field, model: ca, prefix: <p>}``
     - another map (``ca``, ``hp`` or ``sh``) with the parameters ``<p><name>_joint``
   * - ``{type: one_minus, of: h}``
     - one minus another weight

Clouds that only exist in the colder part of the map:

.. code-block:: yaml

   physics:
     T_field: shallow_water
     sw_model: hp
     T_field_mode: two_profile
     maps:
       cloud: {type: step, of: h, threshold: h_c, width: 0.05}

   params:
     - { name: h_c_joint, dist: uniform, low: 0, high: 1, transform: logit, init: 0.3 }

Clouds limited by condensation
------------------------------

``physics.cloud_condensate: Mg2SiO4`` keeps the cloud only in layers that are colder than the condensation curve
(Visscher et al. 2010), for any geometry and cloud scheme:

.. math::

   T_{\rm cond} = \frac{32488}{19.394 - 1.2 \log_{10} p - 2.4 \, {\rm [M/H]}}

with p in bar. It needs the parameter ``cond_MH``, the [M/H] of the curve. ``physics.cond_width`` is the width of the
edge, 20 K if not given. Other species can be added to ``CONDENSATES`` in ``vert_cloud.py``.

Clouds on part of the terminator
--------------------------------

``physics.iceberg_cloud: true`` puts the cloud of any ``vert_cloud`` and ``opac_cloud`` scheme on part of the
terminator, for all transmission geometries:

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Parameter
     - Meaning
   * - ``f_cld``
     - fraction of the terminator with cloud, 1 if not given
   * - ``phi_0_cld``
     - start of the cloud, clockwise from the north pole [deg]. The evening limb is at -90 (default)
   * - ``theta_0_cld``
     - the cloud is on the nightside of this angle [deg], -90 if not given

``log_10_k_cld`` [m\ :sup:`-1`] and ``log_10_p_cld`` [bar] can be used instead of a cloud scheme, for a grey deck as in
POSEIDON. It cannot be used together with ``f_cloud``, ``contri_func`` or another option that places the cloud.

opac
====

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - Option
     - Values
   * - ``wl_master``
     - wavelength grid of the model: a file (``.txt``, ``.npy``) or a list. The wavelengths of the data if not given. It
       must be the grid of the tables for correlated-k
   * - ``full_grid``
     - ``false`` only calculates the wavelengths inside the data bins, ``true`` all of them
   * - ``ck``
     - ``true`` if the ``line`` tables are correlated-k, ``false`` for opacity sampling
   * - ``ck_mix``
     - ``RORR`` (default), ``PRAS``, ``TRANS`` (recommended for transmission). How the k-tables of the species are
       mixed, see below
   * - ``T_interp``
     - ``pchip`` (default), ``linear``. Interpolation of the tables in log T. It is linear in log p
   * - ``cloud_interp``
     - ``pchip`` (default), ``linear``. Interpolation of the ``optics_grid`` tables
   * - ``line``
     - list of ``{species: H2O, path: <table>}``, see :doc:`opacity_line` and :doc:`opacity_ck`
   * - ``ray``
     - list of ``{species: H2}``, see :doc:`opacity_rayleigh`
   * - ``cia``
     - list of ``{species: H2-H2, path: <table>}``, see :doc:`opacity_cia`
   * - ``special``
     - list with ``{species: H-, bf: true, ff: false}``, for bound-free and free-free, see :doc:`opacity_special`
   * - ``cloud``
     - list with the n,k file or optics table of the cloud, ``{path: <file>}``

- ``pchip`` has a continuous gradient at the points of the tables, which helps samplers that use gradients.
- ``TRANS`` is the fastest mixing and recommended for transmission. It cannot be used for emission.
  ``PRAS`` is for ``transit_1d`` and emission.
- Line tables can be ``.zarr.zip``, ``.zarr`` or ``.npz``, and for correlated-k also ``.h5``.
- With ``opac_cloud: file`` the ``cloud`` list has one entry for each species, see below.

profile
=======

Atmospheres from files, for ``file`` in ``vert_Tp``, ``vert_mu``, ``vert_chem``, ``vert_cloud`` and ``opac_cloud``.
They are independent, e.g. a T-p profile from a file can be used with equilibrium chemistry.

.. code-block:: yaml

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

   opac:
     cloud:
       - {species: Mg2SiO4, path: ../../nk_data/Mg2SiO4_amorph.txt, rho: 3.27}
       - {species: Fe,      path: ../../nk_data/Fe.txt,             rho: 7.87}

The files are text with one row per layer in any order, and a header line with the names of the columns:

.. code-block:: text

   # tp_file, mu_amu [g mol-1] and Kzz_cm2s [cm2 s-1] are optional
   p_bar      T_K       mu_amu    Kzz_cm2s
   1.0e-6     850.0     2.33      1.0e10

   # vmr_file
   p_bar      H2O       CO        CH4       NH3

   # cloud_file, one row for each layer and species, sigma is optional
   p_bar      species    q_c        reff_um   sigma
   1.0e-2     Mg2SiO4    1.2e-6     0.85      2.0
   1.0e-2     Fe         3.0e-7     1.40      2.0

- With ``vert_Tp: file`` the pressures of the file are the layers of the model. ``nlay``, ``p_bot`` and ``p_top`` are
  not used. The temperatures of the levels are interpolated between the layers.
- ``Kzz_cm2s`` replaces ``log_10_Kzz`` in ``quench_approx``.
- Every species with an opacity needs a column in the VMR file. H\ :sub:`2` and He fill the rest if they are not given.
- Other profiles are interpolated in log p with a monotone cubic. Outside the pressures of the file VMRs are constant
  and there is no cloud.
- ``q_c`` is the mass of condensate per mass of gas, ``reff_um`` the effective radius [um] and ``rho`` the bulk density
  [g cm\ :sup:`-3`].

.. list-table:: Cloud options
   :header-rows: 1
   :widths: 20 20 60

   * - Option
     - Default
     - Meaning
   * - ``cloud_method``
     - ``lxmie``
     - ``lxmie`` (Mie), ``madt`` (approximate) or ``f18`` (Fisher & Heng 2018)
   * - ``cloud_dist``
     - ``lognormal``
     - ``lognormal`` or ``mono``
   * - ``cloud_sigma``
     - 2.0
     - width of the size distribution without a ``sigma`` column
   * - ``cloud_quad``
     - ``table``
     - integral over the sizes. ``table``: one table of radii for all layers, ``trapz``: radii for each layer, as in
       gCMCRT, ``grid``: precomputed table, with ``grid: <path>`` in the ``opac.cloud`` entry
   * - ``cloud_nr``
     - 400
     - radii in ``table``
   * - ``cloud_nz``
     - 101
     - radii for each layer in ``trapz``
   * - ``f18``
     - ``{Q0: 20, Q1: 1, a: 4}``
     - coefficients for ``f18``, can also be in each ``opac.cloud`` entry

params
======

A list with one entry per parameter:

.. code-block:: yaml

   params:
     - { name: R_s, dist: delta, value: 1.0, transform: identity, init: 1.0 }
     - { name: log_10_g, dist: uniform, low: 2.5, high: 3.5, transform: logit, init: 3.0 }

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Field
     - Meaning
   * - ``name``
     - name of the parameter
   * - ``dist``
     - ``delta`` for fixed parameters, or the prior: ``uniform``, ``normal`` (or ``gaussian``), ``lognormal``. Some
       samplers also have ``log_uniform``, ``beta`` and ``gamma``
   * - ``low``, ``high``
     - limits of ``uniform`` and ``log_uniform``
   * - ``mu``, ``sigma``
     - mean and width of ``normal`` and ``lognormal``
   * - ``value``
     - value of a ``delta`` parameter
   * - ``transform``
     - ``identity`` or ``logit``, and ``log`` for NUTS with ``log_uniform``. Samplers that work on the unit cube do
       not use it
   * - ``init``
     - starting value, not needed for ``delta``
   * - ``marginalise``
     - integrate ``c`` or an offset out of the likelihood, see below

The parameters needed by each scheme are on the page of the scheme. Common to all are ``p_bot`` and ``p_top`` [bar],
and:

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Name
     - Meaning
   * - ``log_10_f_<species>``, ``clr_<species>``
     - abundances of the constant VMR schemes
   * - ``log_10_H_over_H2``
     - H to H\ :sub:`2` ratio, needed for CIA with H and for H\ :sup:`-` free-free
   * - ``log_10_ne_over_ntot``
     - electron fraction, needed for H\ :sup:`-` free-free
   * - ``offset_<group>``
     - offset added to the data of an instrument [ppm]
   * - ``c``
     - log10 of an error added to all data, in the units of the data
   * - ``f_cloud``
     - fraction of the planet with cloud

Offsets and error inflation
---------------------------

With ``marginalise: true`` an offset or ``c`` is integrated out of the likelihood and not sampled. The evidence is the
same and there are fewer parameters, so this is recommended. After sampling they are drawn again for each posterior
sample.

.. code-block:: yaml

   params:
     - { name: c, dist: uniform, low: -15, high: -6, transform: logit, init: -10, marginalise: true }
     - { name: offset_NRS1, dist: delta, value: 0, transform: identity, init: 0 }   # reference instrument
     - { name: offset_NRS2, dist: uniform, low: -500, high: 500, transform: logit, init: 0, marginalise: true }

- Offsets need a ``uniform`` or ``normal`` prior. ``marginalise: numerical`` integrates on a grid of ``marginalise_n``
  points (512) instead of analytically, as a check. All offsets must use the same method.
- ``c`` is integrated on a grid of ``marginalise_n`` points (1024).

The error model is set in the entry of ``c`` with ``jitter_model``:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - ``jitter_model``
     - Error
   * - ``additive`` (default)
     - :math:`s_{i}^{2} = \sigma_{i}^{2} + 10^{2c}` (Line et al. 2015)
   * - ``multiplicative``
     - :math:`s_{i} = 10^{c} \sigma_{i}` (Ruffio et al. 2019), only with ``marginalise: true``

sampling
========

``sampling.engine`` chooses the sampler, and the block with the same name has its options. The methods are compared in
:doc:`samplers`.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - ``engine``
     - Options
   * - ``dynesty``
     - ``nlive``, ``dlogz``, ``bound``, ``sample``, ``maxiter``, ``maxcall``, ``bootstrap``, ``enlarge``,
       ``update_interval``, ``dynamic``, ``print_progress``, ``seed``
   * - ``nautilus``
     - ``n_live``, ``n_eff``, ``f_live``, ``n_shell``, ``n_update``, ``n_batch``, ``n_networks``, ``split_threshold``,
       ``n_like_new_bound``, ``n_like_max``, ``discard_exploration``, ``timeout``, ``equal_weight``, ``vectorized``,
       ``pool``, ``filepath``, ``resume``, ``verbose``, ``seed``
   * - ``pymultinest``
     - ``n_live_points``, ``evidence_tolerance``, ``sampling_efficiency``, ``n_iter_before_update``,
       ``null_log_evidence``, ``max_modes``, ``mode_tolerance``, ``importance_nested_sampling``, ``multimodal``,
       ``const_efficiency_mode``, ``outputfiles_basename``, ``resume``, ``verbose``, ``seed``
   * - ``ultranest``
     - ``num_live_points``, ``min_num_live_points``, ``dlogz``, ``frac_remain``, ``max_iters``, ``use_stepsampler``,
       ``stepsampler_nsteps``, ``stepsampler_direction``, ``log_dir``, ``resume``, ``verbose``, ``show_status``
   * - ``jaxns``
     - ``num_live_points``, ``max_samples``, ``s``, ``k``, ``c``, ``allocation_target``, ``replacement_width``,
       ``termination``, ``posterior_samples``, ``checkpoint_dir``, ``checkpoint_cadence``, ``verbose``, ``seed``
   * - ``blackjax_ns``
     - ``num_live_points``, ``num_inner_steps``, ``num_delete``, ``batch_size``, ``dlogz_stop``, ``posterior_samples``,
       ``jit``, ``seed``
   * - ``nessai``
     - ``nlive``, ``stopping``, ``max_iteration``, ``output``, ``resume``, ``checkpointing``, ``checkpoint_interval``,
       ``pytorch_threads``, ``plot``, ``log_level``, ``seed``
   * - ``blackjax_smc``
     - ``num_particles``, ``num_mcmc_steps``, ``target_ess``, ``max_iterations``, ``batch_size``, ``posterior_samples``,
       ``checkpoint``, ``checkpoint_interval``, ``resume``, ``seed``
   * - ``pocomc``
     - ``n_effective``, ``n_active``, ``n_total``, ``n_evidence``, ``batch_size``, ``posterior_samples``, ``output``,
       ``save_every``, ``pytorch_threads``, ``progress``, ``resume``, ``seed``
   * - ``nuts``
     - ``backend`` (``numpyro`` or ``blackjax``), ``warmup``, ``draws``, ``chains``, ``forward_mode`` (NumPyro),
       ``seed``

Resuming
  With ``resume: true`` a run continues from the checkpoint in its output folder, also if the YAML file has changed.
  ``jaxns`` always continues from a checkpoint in ``checkpoint_dir``. Use a new folder for a new setup.

Batches
  ``batch_size`` sets how many models are calculated together, and so the memory and speed. It does not change the
  result. 0 calculates all of them together (``null`` for ``pocomc``).

``dynesty``
  ``maxiter`` and ``maxcall`` are not used with ``dynamic: true``.

``jaxns``
  ``termination`` has the stopping conditions ``ess``, ``evidence_uncert``, ``dlogZ``, ``max_samples``,
  ``max_num_likelihood_evaluations``, ``rtol`` and ``atol``. ``max_samples`` can end a run before the others are met,
  there is a warning if this happens. ``allocation_target: posterior_improving`` needs fewer models but has a less
  accurate evidence, so do not use it to compare models. ``replacement_width`` is the number of parallel chains, 10
  per parameter if not given.

``blackjax_ns``
  The run stops when :math:`\ln(1 + Z_{\rm live}/Z)` is below ``dlogz_stop``, 0.1 by default. It must be positive.

``blackjax_smc``
  ``target_ess`` is a multiple of ``num_particles``. The error of the evidence is a lower limit, repeat the run with
  other seeds for a full error.

``nessai``
  ``stopping`` is the remaining evidence. Priors without limits are cut at 6 sigma.

``nuts``
  No evidence. The BlackJAX version only runs one chain. ``forward_mode: true`` uses forward derivatives, which are
  slower for most setups.

runtime
=======

.. list-table::
   :header-rows: 1
   :widths: 25 15 60

   * - Option
     - Default
     - Meaning
   * - ``platform``
     - ``cpu``
     - ``cpu``, ``cuda`` (NVIDIA, also ``gpu``) or ``rocm`` (AMD)
   * - ``threads``
     - all
     - number of CPU cores. Linux only, macOS uses all cores. Processes on the same node take different cores
   * - ``cuda_visible_devices``
     - all
     - NVIDIA GPUs to use, e.g. ``"0"`` or ``"0,1"``
   * - ``rocm_visible_devices``
     - all
     - AMD GPUs to use
   * - ``preallocate``
     - ``false``
     - reserve the GPU memory at the start. The environment variable ``XLA_PYTHON_CLIENT_PREALLOCATE`` has priority
   * - ``mem_fraction``
     - 0.75
     - fraction of the GPU memory that can be used. Lower it on an APU, which shares it with the CPU
   * - ``tf_gpu_allocator``
     -
     - sets the environment variable ``TF_GPU_ALLOCATOR``
   * - ``log_compiles``
     - ``true``
     - print when JAX compiles a function and how long it takes
