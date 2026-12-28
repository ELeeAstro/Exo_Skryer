***************
Cloud opacities
***************

``physics.opac_cloud`` gives the extinction, single scattering albedo and asymmetry parameter of the clouds. Most
schemes use the condensate mass mixing ratio from :doc:`vert_cloud`.

Schemes without particles
-------------------------

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - ``opac_cloud``
     - Opacity
     - Parameters
   * - ``grey_const``
     - grey, in every layer
     - ``log_10_k_cld_grey``
   * - ``grey_profile``
     - grey, where ``vert_cloud`` has cloud
     - ``log_10_k_cld_grey``, optional ``cld_ssa``, ``cld_g``
   * - ``grey_qc``
     - grey opacity per gram of condensate, follows the cloud profile
     - ``log_10_k_cld_grey``, optional ``cld_ssa``, ``cld_g``
   * - ``powerlaw``
     - grey and power law
     - ``log_10_k_cld_grey``, ``log_10_k_cld_Ray``, ``alpha_cld``, ``wl_ref_cld``
   * - ``deck``, ``haze``, ``deck_haze``
     - opaque deck and power law haze of POSEIDON
     - ``log_10_p_deck``, and ``log_10_a_haze``, ``gamma_haze``
   * - ``prt_deck_powerlaw``
     - opaque deck and power law of petitRADTRANS
     - ``log_10_p_cloud``, ``log_10_kappa_0``, ``gamma_scat``

The haze opacity of the POSEIDON schemes is

.. math::

   \kappa \rho = n \, a \, \sigma_{0} \left(\frac{\lambda}{0.35 \, \mu {\rm m}}\right)^{\gamma},
   \quad \sigma_{0} = 5.31 \times 10^{-27} \, {\rm cm}^{2}

The deck, haze and ``prt_deck_powerlaw`` schemes do not need a ``vert_cloud``, use ``none``.

Schemes with particles
----------------------

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - ``opac_cloud``
     - Opacity
     - Parameters
   * - ``f18``
     - extinction fit of Fisher & Heng (2018)
     - ``log_10_cld_r``, ``cld_rho``, ``cld_Q0``, ``cld_Q1``, ``cld_a``
   * - ``f18_skew``
     - as ``f18``, with a skew-normal feature
     - as ``f18``, and ``cld_amp``, ``cld_lam0``, ``cld_omega``, ``cld_xi``, ``cld_x0``
   * - ``direct_nk``
     - retrieved n and k at 13 wavelengths, one particle size
     - ``log_10_cld_r``, ``cld_rho``, ``wl_node_0`` to ``wl_node_12``, ``n_0`` to ``n_12``, ``log_10_k_0`` to
       ``log_10_k_12``
   * - ``nk_f18_blend``
     - ``direct_nk`` and ``f18``
     - both, with ``log_10_cld_r_f18`` and ``cld_rho_f18``
   * - ``madt_rayleigh``
     - Rayleigh and modified anomalous diffraction theory, with a n,k file
     - ``log_10_cld_r``, ``cld_rho``, ``cld_sigma``
   * - ``lxmie``
     - Mie theory (LX-MIE, Kitzmann & Heng 2018), with a n,k file
     - ``log_10_cld_r``, ``cld_rho``, ``cld_sigma``
   * - ``optics_grid``
     - Mie theory from a table of size-averaged optics
     - ``log_10_cld_r`` or ``log_10_cld_r_eff``, ``cld_rho``, ``cld_sigma``, optional ``cld_r_gamma``
   * - ``file``
     - several species from a cloud file
     - see ``profile`` in :doc:`yaml_configuration`

- Radii are log10 of the radius [um], ``cld_rho`` is the bulk density [g cm\ :sup:`-3`].
- ``physics.cloud_dist`` is ``mono`` or ``lognormal``, with geometric width ``cld_sigma``.
- ``optics_grid`` is much faster than ``lxmie``. The tables are made with ``opac_data/Mie_grid``.

For a single particle size the opacity per gram of atmosphere is

.. math::

   \kappa = \frac{3 \, q_{\rm c} \, Q_{\rm ext}}{4 \rho_{\rm c} r}

Example with a Mie table
------------------------

.. code-block:: yaml

   physics:
     vert_cloud: f_sed
     opac_cloud: optics_grid
     cloud_dist: lognormal

   opac:
     cloud:
       - {path: ../../opac_data/cld/mg2sio4_amorph_optics_grid.zarr.zip}

   params:
     - { name: log_10_cld_r_eff, dist: uniform, low: -2, high: 2, transform: logit, init: 0.0 }
     - { name: cld_sigma, dist: uniform, low: 1.1, high: 3.0, transform: logit, init: 2.0 }
     - { name: cld_rho, dist: delta, value: 3.27, transform: identity, init: 3.27 }

With ``cld_r_gamma`` the radius follows the cloud profile, :math:`r = r_{\rm base} (q_{\rm c}/q_{\rm c,base})^{\gamma}`.
Without it the radius is constant with height. Radii outside the table are held at its edge.
