**************
Cloud profiles
**************

The cloud profile is the mass mixing ratio of condensate, set with ``physics.vert_cloud``, see `~exo_skryer.vert_cloud`:

.. math::

  q_{\rm c} = \frac{\rho_{\rm c}}{\rho_{\rm a}}

with the density of the condensate :math:`\rho_{\rm c}` and of the atmosphere :math:`\rho_{\rm a}` [g cm\ :sup:`-3`].
The opacity is calculated from it with ``physics.opac_cloud``, see :doc:`opacity_cloud`.

.. list-table::
   :header-rows: 1
   :widths: 18 42 40

   * - ``vert_cloud``
     - Profile
     - Parameters
   * - ``none``
     - no condensate
     -
   * - ``constant``
     - constant :math:`q_{\rm c}`
     - ``log_10_q_c``
   * - ``slab``
     - constant between two pressures
     - ``log_10_q_c``, ``log_10_p_top_slab``, ``log_10_dp_slab``
   * - ``f_sed``
     - power law above a cloud base
     - ``log_10_q_c``, ``log_10_f_sed``, ``log_10_p_base``
   * - ``f_sed_beta``
     - as ``f_sed``, with an exponential above the base and a tail below it
     - ``log_10_q_c``, ``log_10_p_base``, ``log_10_alpha_top``, ``log_10_beta_0``, optional ``alpha_bot``
   * - ``file``
     - from a file
     - see ``profile`` in :doc:`yaml_configuration`

- Pressures are log10 bar. ``log_10_dp_slab`` is log10 of the pressure width [bar], not a width in dex.
- A layer that contains a slab edge or cloud base is filled in proportion to its mass inside the cloud, so that the
  spectrum changes smoothly with the pressure of the edge. The plots below use whole layers.
- ``physics.cloud_condensate`` keeps the cloud only where it is colder than the condensation curve, see
  :doc:`yaml_configuration`.

None
----

.. math::

  q_{\rm c}(p) = 0

Use this for a clear atmosphere, or for deck and haze opacities that do not need a profile.

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import isothermal
   from exo_skryer.vert_cloud import no_cloud
   from exo_skryer.data_constants import bar, kb, amu

   # Pressure grid (levels → layers)
   nlev = 100
   p_lev = np.logspace(np.log10(100.0), np.log10(1e-6), nlev) * bar
   p_lay = (p_lev[1:] - p_lev[:-1]) / np.log(p_lev[1:] / p_lev[:-1])

   # Simple isothermal background state
   T_lev, T_lay = isothermal(p_lev, {"T_iso": 1200.0})
   mu_lay = np.full_like(T_lay, 2.33)  # amu
   nd_lay = p_lay / (kb * T_lay)       # cm^-3
   rho_lay = nd_lay * mu_lay * amu     # g cm^-3

   q_c_lay = no_cloud(p_lay, T_lay, mu_lay, rho_lay, nd_lay, params={})
   q_c_lay = np.asarray(q_c_lay)

   fig, ax = plt.subplots(figsize=(9, 4.5))
   # Show zero regions on log-x by flooring at a tiny value.
   q_floor = 1e-12
   q_plot = np.maximum(q_c_lay, q_floor)
   ax.loglog(q_plot, p_lay / bar, c="k")
   ax.set_xlim(1e-12, 1e-5)
   ax.set_xlabel(r"$q_c$ [g g$^{-1}$]", fontsize=14)
   ax.set_ylabel("pressure [bar]", fontsize=14)
   ax.set_title(r"No Cloud (floored at $10^{-12}$ for log-x)", fontsize=12)
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_cloud: none

Constant
--------

.. math::

  q_{\rm c}(p) = q_{\rm c, const}

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import isothermal
   from exo_skryer.vert_cloud import const_profile
   from exo_skryer.data_constants import bar, kb, amu

   # Create pressure grid
   nlev = 100
   p_lev = np.logspace(np.log10(100.0), np.log10(1e-6), nlev) * bar
   p_lay = (p_lev[1:] - p_lev[:-1]) / np.log(p_lev[1:] / p_lev[:-1])

   # Background state (only needed to satisfy kernel signature)
   T_lev, T_lay = isothermal(p_lev, {"T_iso": 1200.0})
   mu_lay = np.full_like(T_lay, 2.33)  # amu
   nd_lay = p_lay / (kb * T_lay)       # cm^-3
   rho_lay = nd_lay * mu_lay * amu     # g cm^-3

   q_c_lay = const_profile(
       p_lay, T_lay, mu_lay, rho_lay, nd_lay,
       params={"log_10_q_c": -6.0},
   )
   q_c_lay = np.asarray(q_c_lay)

   # Plot
   fig, ax = plt.subplots(figsize=(9, 4.5))
   ax.loglog(q_c_lay, p_lay / bar, c="orchid")
   ax.set_xlim(1e-12, 1e-5)
   ax.set_xlabel(r"$q_c$ [g g$^{-1}$]", fontsize=14)
   ax.set_ylabel("pressure [bar]", fontsize=14)
   ax.set_title("Constant Cloud Profile", fontsize=12)
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_cloud: constant

   params:
     - { name: log_10_q_c, dist: uniform, low: -12, high: -2, transform: logit, init: -6 }

Slab
----

.. math::

   q_{\rm c}(p) = \begin{cases}
      q_{\rm c, slab}, & p_{\rm top} \le p \le p_{\rm top} + \Delta p \\
      0,               & {\rm elsewhere}
   \end{cases}

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import isothermal
   from exo_skryer.vert_cloud import slab_profile
   from exo_skryer.data_constants import bar, kb, amu

   nlev = 100
   p_lev = np.logspace(np.log10(100.0), np.log10(1e-6), nlev) * bar
   p_lay = (p_lev[1:] - p_lev[:-1]) / np.log(p_lev[1:] / p_lev[:-1])

   T_lev, T_lay = isothermal(p_lev, {"T_iso": 1200.0})
   mu_lay = np.full_like(T_lay, 2.33)
   nd_lay = p_lay / (kb * T_lay)
   rho_lay = nd_lay * mu_lay * amu

   params = {
       "log_10_q_c": -6.0,
       "log_10_p_top_slab": -2.0,  # P_top = 0.01 bar
       "log_10_dp_slab": 1.0,      # Delta_p = 10 bar -> P_bot ~ 10 bar
   }
   q_c_lay = slab_profile(p_lay, T_lay, mu_lay, rho_lay, nd_lay, params=params)
   q_c_lay = np.asarray(q_c_lay)

   fig, ax = plt.subplots(figsize=(9, 4.5))
   # Log-log plot: floor zeros (outside the slab) to show the zero regions too.
   q_floor = 1e-12
   q_plot = np.maximum(q_c_lay, q_floor)
   ax.loglog(q_plot, p_lay / bar, c="tab:blue")
   ax.set_xlim(1e-12, 1e-5)
   ax.set_xlabel(r"$q_c$ [g g$^{-1}$]", fontsize=14)
   ax.set_ylabel("pressure [bar]", fontsize=14)
   ax.set_title(r"Slab Cloud Profile (floored at $10^{-12}$ for log-x)", fontsize=12)
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_cloud: slab

   params:
     - { name: log_10_q_c, dist: uniform, low: -12, high: -2, transform: logit, init: -6 }
     - { name: log_10_p_top_slab, dist: uniform, low: -6, high: 2, transform: logit, init: -2 }
     - { name: log_10_dp_slab, dist: uniform, low: -2, high: 2, transform: logit, init: 0.5 }

f_sed
-----

A power law above the cloud base with the sedimentation efficiency :math:`f_{\rm sed}` as exponent (Ackerman & Marley
2001). Small :math:`f_{\rm sed}` gives extended clouds, large :math:`f_{\rm sed}` thin clouds.

.. math::

   q_{\rm c}(p) = \begin{cases}
      q_{\rm c, base} \left(\frac{p}{p_{\rm base}}\right)^{f_{\rm sed}} &  p \le p_{\rm base} \\
      0 & p > p_{\rm base}
   \end{cases}

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import isothermal
   from exo_skryer.vert_cloud import f_sed_profile
   from exo_skryer.data_constants import bar, kb, amu

   nlev = 100
   p_lev = np.logspace(np.log10(100.0), np.log10(1e-6), nlev) * bar
   p_lay = (p_lev[1:] - p_lev[:-1]) / np.log(p_lev[1:] / p_lev[:-1])

   T_lev, T_lay = isothermal(p_lev, {"T_iso": 1200.0})
   mu_lay = np.full_like(T_lay, 2.33)
   nd_lay = p_lay / (kb * T_lay)
   rho_lay = nd_lay * mu_lay * amu

   params = {
       "log_10_q_c": -6.0,
       "log_10_f_sed": 0.0,
       "log_10_p_base": -1.0,    # base pressure (bar)
   }
   q_c_lay = f_sed_profile(p_lay, T_lay, mu_lay, rho_lay, nd_lay, params=params)
   q_c_lay = np.asarray(q_c_lay)

   fig, ax = plt.subplots(figsize=(9, 4.5))
   # Log-log plot: floor zeros (below the base) to show the zero regions too.
   q_floor = 1e-12
   q_plot = np.maximum(q_c_lay, q_floor)
   ax.loglog(q_plot, p_lay / bar, c="tab:green")
   ax.set_xlim(1e-12, 1e-5)
   ax.set_xlabel(r"$q_c$ [g g$^{-1}$]", fontsize=14)
   ax.set_ylabel("pressure [bar]", fontsize=14)
   ax.set_title(r"$f_{\rm sed}$ Cloud Profile (floored at $10^{-12}$ for log-x)", fontsize=12)
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_cloud: f_sed

   params:
     - { name: log_10_q_c, dist: uniform, low: -12, high: -2, transform: logit, init: -6 }
     - { name: log_10_f_sed, dist: uniform, low: -2, high: 2, transform: logit, init: 0.0 }
     - { name: log_10_p_base, dist: uniform, low: -6, high: 2, transform: logit, init: -1 }

f_sed_beta
----------

A power law with an exponential drop above the base, and a steep power law below it where the condensate evaporates:

.. math::

   q_{\rm c}(p) = \begin{cases}
      q_{\rm c, base} \left(\frac{p}{p_{\rm base}}\right)^{\alpha_{\rm top}}
         \exp\left[\beta_0 \left(\frac{p}{p_{\rm base}} - 1\right)\right] &  p \le p_{\rm base} \\
      q_{\rm c, base} \left(\frac{p}{p_{\rm base}}\right)^{-\alpha_{\rm bot}} & p > p_{\rm base}
   \end{cases}

:math:`\beta_0` = 0 is a ``f_sed`` profile above the base. ``alpha_bot`` is 20 if not given.

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import isothermal
   from exo_skryer.vert_cloud import f_sed_beta_profile
   from exo_skryer.data_constants import bar, kb, amu

   nlev = 100
   p_lev = np.logspace(np.log10(100.0), np.log10(1e-6), nlev) * bar
   p_lay = (p_lev[1:] - p_lev[:-1]) / np.log(p_lev[1:] / p_lev[:-1])

   T_lev, T_lay = isothermal(p_lev, {"T_iso": 1200.0})
   mu_lay = np.full_like(T_lay, 2.33)
   nd_lay = p_lay / (kb * T_lay)
   rho_lay = nd_lay * mu_lay * amu

   params = {
       "log_10_q_c": -6.0,
       "log_10_p_base": -1.0,     # base pressure (bar)
       "log_10_alpha_top": 0.3,
       "log_10_beta_0": 0.0,
   }
   q_c_lay = f_sed_beta_profile(p_lay, T_lay, mu_lay, rho_lay, nd_lay, params=params)
   q_c_lay = np.asarray(q_c_lay)

   fig, ax = plt.subplots(figsize=(9, 4.5))
   q_floor = 1e-12
   q_plot = np.maximum(q_c_lay, q_floor)
   ax.loglog(q_plot, p_lay / bar, c="tab:purple")
   ax.set_xlim(1e-12, 1e-5)
   ax.set_xlabel(r"$q_c$ [g g$^{-1}$]", fontsize=14)
   ax.set_ylabel("pressure [bar]", fontsize=14)
   ax.set_title(r"$f_{\rm sed}$-$\beta$ Cloud Profile (floored at $10^{-12}$ for log-x)", fontsize=12)
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_cloud: f_sed_beta

   params:
     - { name: log_10_q_c, dist: uniform, low: -12, high: -2, transform: logit, init: -6 }
     - { name: log_10_p_base, dist: uniform, low: -6, high: 2, transform: logit, init: -1 }
     - { name: log_10_alpha_top, dist: uniform, low: -2, high: 1, transform: logit, init: 0.3 }
     - { name: log_10_beta_0, dist: uniform, low: -2, high: 2, transform: logit, init: 0.0 }
