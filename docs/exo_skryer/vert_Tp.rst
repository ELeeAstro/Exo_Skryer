*****************************
Temperature-pressure profiles
*****************************

The T-p profile is set with ``physics.vert_Tp``, see `~exo_skryer.vert_Tp`. Temperatures are calculated at the levels,
and a layer has the mean of its two levels.

.. list-table::
   :header-rows: 1
   :widths: 20 42 38

   * - ``vert_Tp``
     - Profile
     - Parameters
   * - ``isothermal``
     - constant temperature
     - ``T_iso``
   * - ``barstow``
     - isothermal layers with an adiabat between them
     - ``T_strat``
   * - ``strat_rcb``
     - isothermal stratosphere joined to a deep adiabat
     - ``T_strat``, ``T_deep``, ``log_10_p_strat``, ``log_10_p_rcb``, optional ``kappa_ad``
   * - ``milne``
     - grey, internal heat only
     - ``T_int``, ``log_10_k_ir``, ``log_10_g``
   * - ``modified_milne``
     - as ``milne``, with a free skin temperature
     - and ``T_ratio``, ``log_10_p_t``, ``beta``
   * - ``guillot``
     - semi-grey, with irradiation
     - ``T_int``, ``T_eq``, ``log_10_k_ir``, ``log_10_gam_v``, ``log_10_g``, ``f_hem``
   * - ``modified_guillot``
     - as ``guillot``, with a free upper atmosphere
     - and ``q_irr_0``, ``log_10_p_t``, ``beta``
   * - ``line``
     - semi-grey, with two visible channels
     - ``T_int``, ``T_eq``, ``log_10_k_ir``, ``log_10_gam_v1``, ``log_10_gam_v2``, ``alpha``, ``log_10_g``, ``f_hem``
   * - ``picket_fence``
     - semi-grey, with two infrared opacities
     - ``T_int``, ``T_eq``, ``log_10_k_ir``, ``log_10_gam_v``, ``log_10_R``, ``Beta``, ``log_10_g``, ``f_hem``
   * - ``mands``
     - three regions, allows inversions
     - ``a1``, ``a2``, ``log_10_P1``, ``log_10_P2``, ``log_10_P3``, ``T_ref``
   * - ``file``
     - from a file
     - see ``profile`` in :doc:`yaml_configuration`

Temperatures are in K, pressures in log10 bar, ``log_10_k_ir`` is log10 of the infrared opacity [cm\ :sup:`2` g\
:sup:`-1`]
and ``log_10_g`` log10 of the gravity [cm s\ :sup:`-2`]. ``f_hem`` is the redistribution factor, 0.25 for the full
planet and 0.5 for the dayside.

Isothermal
----------

.. math::

   T(p) = T_{\rm iso}

An isothermal atmosphere has no spectral features in emission.

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import isothermal
   from exo_skryer.data_constants import bar

   # Create pressure grid
   nlev = 100
   p_bot = np.log10(100.0)
   p_top = np.log10(1e-6)
   p_lev = np.logspace(p_bot, p_top, nlev) * bar  # 1e-6 to 100 bar in dyne/cm²

   # Example parameters
   params = {"T_iso": 400.0}
   T_lev, T_lay = isothermal(p_lev, params)

   # Plot
   fig, ax = plt.subplots(figsize=(10, 5))
   ax.semilogy(T_lev, p_lev/bar, c='orchid')
   ax.set_xlabel('Temperature [K]', fontsize=16)
   ax.set_ylabel('pressure [bar]', fontsize=16)
   ax.set_title('Isothermal T-p Profile', fontsize=14)
   ax.tick_params(labelsize=14)
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_Tp: isothermal

   params:
     - { name: T_iso, dist: uniform, low: 500.0, high: 2000.0, transform: logit, init: 1000.0 }

Barstow (2020)
--------------

The profile of `Barstow (2020) <https://ui.adsabs.harvard.edu/abs/2020MNRAS.497.4183B/abstract>`_:

.. math::

   T(p) = \begin{cases}
      T_{\rm strat} &  p \le p_1 \\
      T_{\rm strat} \left(\frac{p}{p_1}\right)^{\kappa} & p_1 < p < p_2 \\
      T_{\rm strat} \left(\frac{p_2}{p_1}\right)^{\kappa}  & p \ge p_2
   \end{cases}

with :math:`p_1` = 0.1 bar, :math:`p_2` = 1 bar and :math:`\kappa` = 2/7.

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import Barstow
   from exo_skryer.data_constants import bar

   # Create pressure grid
   nlev = 100
   p_bot = np.log10(100.0)
   p_top = np.log10(1e-6)
   p_lev = np.logspace(p_bot, p_top, nlev) * bar

   # Example parameters
   params = {"T_strat": 300.0}
   T_lev, T_lay = Barstow(p_lev, params)

   # Plot
   fig, ax = plt.subplots(figsize=(10, 5))
   ax.semilogy(T_lev, p_lev/bar, c='crimson')
   ax.set_xlabel('Temperature [K]', fontsize=16)
   ax.set_ylabel('pressure [bar]', fontsize=16)
   ax.set_title('Barstow (2020) T-p Profile', fontsize=14)
   ax.tick_params(labelsize=14)
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_Tp: barstow

   params:
     - { name: T_strat, dist: uniform, low: 100.0, high: 1000.0, transform: logit, init: 300.0 }

Stratosphere and radiative-convective boundary
----------------------------------------------

``strat_rcb`` is isothermal above :math:`p_{\rm strat}`, linear in log p down to the radiative-convective boundary
(RCB), and an adiabat below:

.. math::

   T(p) = \begin{cases}
      T_{\rm strat} &  p \le p_{\rm strat} \\
      T_{\rm strat} + \left(T_{\rm deep} - T_{\rm strat}\right)
      \frac{\log p - \log p_{\rm strat}}{\log p_{\rm rcb} - \log p_{\rm strat}} & p_{\rm strat} < p < p_{\rm rcb} \\
      T_{\rm deep} \left(\frac{p}{p_{\rm rcb}}\right)^{\kappa}  & p \ge p_{\rm rcb}
   \end{cases}

``kappa_ad`` is 2/7 if not given. In models with several columns only ``T_strat`` can differ between them, as they share
the deep atmosphere.

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import strat_rcb
   from exo_skryer.data_constants import bar

   # Create pressure grid
   nlev = 100
   p_bot = np.log10(100.0)
   p_top = np.log10(1e-6)
   p_lev = np.logspace(p_bot, p_top, nlev) * bar

   # Example parameters
   params = {
       "T_strat": 1000.0,
       "T_deep": 2000.0,
       "log_10_p_strat": -2.0,
       "log_10_p_rcb": 1.0
   }
   T_lev, T_lay = strat_rcb(p_lev, params)

   # Plot
   fig, ax = plt.subplots(figsize=(10, 5))
   ax.semilogy(T_lev, p_lev/bar, c='slateblue')
   ax.set_xlabel('Temperature [K]', fontsize=16)
   ax.set_ylabel('pressure [bar]', fontsize=16)
   ax.set_title('Stratosphere and RCB T-p Profile', fontsize=14)
   ax.tick_params(labelsize=14)
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_Tp: strat_rcb

   params:
     - { name: T_strat, dist: uniform, low: 500.0, high: 1800.0, transform: logit, init: 1000.0 }
     - { name: T_deep, dist: uniform, low: 1000.0, high: 3000.0, transform: logit, init: 2000.0 }
     - { name: log_10_p_strat, dist: uniform, low: -4, high: 0, transform: logit, init: -2 }
     - { name: log_10_p_rcb, dist: delta, value: 1.0, transform: identity, init: 1.0 }

Milne
-----

Radiative equilibrium of a grey atmosphere with internal heat only:

.. math::

   T^{4} = \frac{3}{4}T_{\rm int}^{4}\left[q(\tau) + \tau\right], \quad \tau = \frac{\kappa_{\rm ir}}{g} p

The Hopf function :math:`q(\tau)` goes from :math:`1/\sqrt{3}` at the top to 0.71 at depth.

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import Milne
   from exo_skryer.data_constants import bar

   # Create pressure grid
   nlev = 100
   p_bot = np.log10(1000.0)
   p_top = np.log10(1e-5)
   p_lev = np.logspace(p_bot, p_top, nlev) * bar

   # Example parameters for a brown dwarf
   params = {
       "T_int": 1000.0,
       "log_10_g": 4.5,
       "log_10_k_ir": -2.0
   }
   T_lev, T_lay = Milne(p_lev, params)

   # Plot
   fig, ax = plt.subplots(figsize=(10, 5))
   ax.semilogy(T_lev, p_lev/bar, c='forestgreen')
   ax.set_xlabel('Temperature [K]', fontsize=16)
   ax.set_ylabel('pressure [bar]', fontsize=16)
   ax.set_title('Milne T-p Profile', fontsize=14)
   ax.tick_params(labelsize=14)
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_Tp: milne

   params:
     - { name: log_10_g, dist: uniform, low: 4.0, high: 5.5, transform: logit, init: 5.0 }
     - { name: T_int, dist: uniform, low: 500.0, high: 1500.0, transform: logit, init: 1000.0 }
     - { name: log_10_k_ir, dist: uniform, low: -6, high: 6, transform: logit, init: -2 }

Modified Milne
--------------

The Hopf function is replaced by a stretched exponential in pressure, so that the skin temperature is free:

.. math::

   T^{4} = \frac{3}{4}T_{\rm int}^{4}\left[q(p) + \tau\right]

.. math::

   q(p) = q_{\infty} + (q_{0} - q_{\infty}) \exp\left[-\left(\frac{p}{p_{\rm t}}\right)^{\beta}\right],
   \quad q_{0} = \frac{4}{3} T_{\rm ratio}^{4}, \quad T_{\rm ratio} = \frac{T_{\rm skin}}{T_{\rm int}}

with :math:`q_{\infty}` = 0.71, the transition pressure :math:`p_{\rm t}` and the stretching exponent :math:`\beta`.
It can follow cloud free radiative-convective models closely.

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import Modified_Milne
   from exo_skryer.data_constants import bar

   # Create pressure grid
   nlev = 100
   p_bot = np.log10(1000.0)
   p_top = np.log10(1e-5)
   p_lev = np.logspace(p_bot, p_top, nlev) * bar

   # Example parameters
   params = {
       "T_int": 1000.0,
       "T_ratio": 0.4,
       "log_10_g": 4.5,
       "log_10_k_ir": -2.0,
       "log_10_p_t": 0.0,
       "beta": 0.55
   }
   T_lev, T_lay = Modified_Milne(p_lev, params)

   # Plot
   fig, ax = plt.subplots(figsize=(10, 5))
   ax.semilogy(T_lev, p_lev/bar, c='dodgerblue')
   ax.set_xlabel('Temperature [K]', fontsize=16)
   ax.set_ylabel('pressure [bar]', fontsize=16)
   ax.set_title('Modified Milne T-p Profile', fontsize=14)
   ax.tick_params(labelsize=14)
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_Tp: modified_milne

   params:
     - { name: log_10_g, dist: uniform, low: 4.0, high: 5.5, transform: logit, init: 4.5 }
     - { name: T_int, dist: uniform, low: 500.0, high: 1500.0, transform: logit, init: 1000.0 }
     - { name: T_ratio, dist: uniform, low: 0.0, high: 1.0, transform: logit, init: 0.4 }
     - { name: log_10_k_ir, dist: uniform, low: -6, high: 6, transform: logit, init: -2 }
     - { name: log_10_p_t, dist: uniform, low: -3, high: 2, transform: logit, init: 0.0 }
     - { name: beta, dist: uniform, low: 0.3, high: 1.0, transform: logit, init: 0.55 }

Guillot (2010)
--------------

Semi-grey radiative equilibrium with internal and external heating, `Guillot (2010)
<https://www.aanda.org/articles/aa/abs/2010/10/aa13396-09/aa13396-09.html>`_:

.. math::

   T^{4} = \frac{3T_{\rm int}^{4}}{4}\left[\frac{2}{3} + \tau\right]
   + \frac{3T_{\rm eq}^{4}}{4}4f_{\rm hem}\left[\frac{2}{3} + \frac{1}{\gamma_{\rm v}\sqrt{3}}
   + \left(\frac{\gamma_{\rm v}}{\sqrt{3}} - \frac{1}{\gamma_{\rm v}\sqrt{3}}\right)
   e^{-\gamma_{\rm v}\tau\sqrt{3}}\right]

:math:`\gamma_{\rm v}` is the visible to infrared opacity ratio. The profile is inverted for :math:`\gamma_{\rm v}` > 1.

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import Guillot
   from exo_skryer.data_constants import bar

   # Create pressure grid
   nlev = 100
   p_bot = np.log10(100.0)
   p_top = np.log10(1e-6)
   p_lev = np.logspace(p_bot, p_top, nlev) * bar

   # Example parameters for a hot Jupiter
   params = {
       "T_int": 100.0,
       "T_eq": 1000.0,
       "log_10_k_ir": -2.0,
       "log_10_gam_v": -2,
       "log_10_g": 3.0,
       "f_hem": 0.25
   }
   T_lev, T_lay = Guillot(p_lev, params)

   # Plot
   fig, ax = plt.subplots(figsize=(10, 5))
   ax.semilogy(T_lev, p_lev/bar, c='darkorange')
   ax.set_xlabel('Temperature [K]', fontsize=16)
   ax.set_ylabel('pressure [bar]', fontsize=16)
   ax.set_title('Guillot (2010) T-p Profile', fontsize=14)
   ax.tick_params(labelsize=14)
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_Tp: guillot

   params:
     - { name: T_int, dist: uniform, low: 100.0, high: 1000.0, transform: logit, init: 500.0 }
     - { name: T_eq, dist: uniform, low: 1000.0, high: 3000.0, transform: logit, init: 1500.0 }
     - { name: log_10_k_ir, dist: uniform, low: -6, high: 6, transform: logit, init: -2 }
     - { name: log_10_gam_v, dist: uniform, low: -3, high: 3, transform: logit, init: 0.0 }
     - { name: log_10_g, dist: uniform, low: 2.0, high: 4.0, transform: logit, init: 3.0 }
     - { name: f_hem, dist: delta, value: 0.25, transform: identity, init: 0.25}

Modified Guillot
----------------

The 2/3 of the irradiation term is replaced by a function of pressure, so that the upper atmosphere is not isothermal:

.. math::

   q_{\rm irr}(p) = q_{\infty} + \left(q_{{\rm irr},0} - q_{\infty}\right)
   \exp\left[-\left(\frac{p}{p_{\rm t}}\right)^{\beta}\right], \quad q_{\infty}=0.71

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import Modified_Guillot
   from exo_skryer.data_constants import bar

   # Create pressure grid
   nlev = 100
   p_bot = np.log10(100.0)
   p_top = np.log10(1e-6)
   p_lev = np.logspace(p_bot, p_top, nlev) * bar

   # Example parameters
   params = {
       "T_int": 100.0,
       "T_eq": 1000.0,
       "log_10_k_ir": -2.0,
       "log_10_gam_v": -2.0,
       "log_10_g": 3.0,
       "f_hem": 0.25,
       "q_irr_0": 0.1,
       "log_10_p_t": -1.0,
       "beta": 0.5
   }
   T_lev, T_lay = Modified_Guillot(p_lev, params)

   # Plot
   fig, ax = plt.subplots(figsize=(10, 5))
   ax.semilogy(T_lev, p_lev/bar, c='goldenrod')
   ax.set_xlabel('Temperature [K]', fontsize=16)
   ax.set_ylabel('pressure [bar]', fontsize=16)
   ax.set_title('Modified Guillot T-p Profile', fontsize=14)
   ax.tick_params(labelsize=14)
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_Tp: modified_guillot

   params:
     - { name: T_int, dist: uniform, low: 100.0, high: 1000.0, transform: logit, init: 500.0 }
     - { name: T_eq, dist: uniform, low: 1000.0, high: 3000.0, transform: logit, init: 1500.0 }
     - { name: log_10_k_ir, dist: uniform, low: -6, high: 6, transform: logit, init: -2.0 }
     - { name: log_10_gam_v, dist: uniform, low: -3, high: 3, transform: logit, init: 0.0 }
     - { name: log_10_g, dist: uniform, low: 2.0, high: 4.0, transform: logit, init: 3.0 }
     - { name: f_hem, dist: delta, value: 0.25, transform: identity, init: 0.25 }
     - { name: q_irr_0, dist: uniform, low: 0.01, high: 1.0, transform: logit, init: 0.3 }
     - { name: log_10_p_t, dist: uniform, low: -8.0, high: 2.0, transform: logit, init: -2.0 }
     - { name: beta, dist: uniform, low: 0.1, high: 1.0, transform: logit, init: 0.5 }

Line (2013)
-----------

As Guillot, with two visible channels, `Line et al. (2013)
<https://ui.adsabs.harvard.edu/abs/2013ApJ...775..137L/abstract>`_:

.. math::

   T^{4} = \frac{3T_{\rm int}^{4}}{4}\left(\frac{2}{3} + \tau\right)
   + \frac{3T_{\rm irr}^{4}}{4}(1-\alpha)\,\xi(\tau,\gamma_{v1})
   + \frac{3T_{\rm irr}^{4}}{4}\alpha\,\xi(\tau,\gamma_{v2}), \quad T_{\rm irr}^{4} = 4 f_{\rm hem} T_{\rm eq}^{4}

.. math::

   \xi(\tau,\gamma) = \frac{2}{3} + \frac{2}{3\gamma}\left[1 + \left(\frac{\gamma\tau}{2} - 1\right)e^{-\gamma\tau}\right]
   + \frac{2\gamma}{3}\left(1 - \frac{\tau^{2}}{2}\right) E_{2}(\gamma\tau)

where :math:`E_{2}` is the exponential integral and :math:`\alpha` the share of the second channel.

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import Line
   from exo_skryer.data_constants import bar

   # Create pressure grid
   nlev = 100
   p_bot = np.log10(100.0)
   p_top = np.log10(1e-4)
   p_lev = np.logspace(p_bot, p_top, nlev) * bar

   # Example parameters
   params = {
       "T_int": 100.0,
       "T_eq": 1000.0,
       "log_10_k_ir": -2.0,
       "log_10_gam_v1": -2.0,
       "log_10_gam_v2": -1.0,
       "log_10_g": 3.0,
       "f_hem": 0.25,
       "alpha": 0.5
   }
   T_lev, T_lay = Line(p_lev, params)

   # Plot
   fig, ax = plt.subplots(figsize=(10, 5))
   ax.semilogy(T_lev, p_lev/bar, c='teal')
   ax.set_xlabel('Temperature [K]', fontsize=16)
   ax.set_ylabel('pressure [bar]', fontsize=16)
   ax.set_title('Line et al. (2013) T-p Profile', fontsize=14)
   ax.tick_params(labelsize=14)
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_Tp: line

   params:
     - { name: T_int, dist: uniform, low: 100.0, high: 1000.0, transform: logit, init: 500.0 }
     - { name: T_eq, dist: uniform, low: 500.0, high: 3000.0, transform: logit, init: 1500.0 }
     - { name: log_10_k_ir, dist: uniform, low: -6, high: 6, transform: logit, init: -2 }
     - { name: log_10_gam_v1, dist: uniform, low: -3, high: 3, transform: logit, init: -2.0 }
     - { name: log_10_gam_v2, dist: uniform, low: -3, high: 3, transform: logit, init: -1.0 }
     - { name: log_10_g, dist: uniform, low: 2.0, high: 4.0, transform: logit, init: 3.0 }
     - { name: f_hem, dist: delta, value: 0.25, transform: identity, init: 0.25}
     - { name: alpha, dist: uniform, low: 0.0, high: 1.0, transform: logit, init: 0.5 }

Picket fence
------------

Two infrared opacities, for lines and continuum (Parmentier & Guillot 2014; Parmentier et al. 2015). ``log_10_R`` is
log10 of the ratio of the two opacities and ``Beta`` the fraction of the spectrum with the first one. ``log_10_R`` = 0
is the grey limit.

.. code-block:: yaml

   physics:
     vert_Tp: picket_fence

   params:
     - { name: T_int, dist: uniform, low: 100.0, high: 1000.0, transform: logit, init: 500.0 }
     - { name: T_eq, dist: uniform, low: 500.0, high: 3000.0, transform: logit, init: 1500.0 }
     - { name: log_10_k_ir, dist: uniform, low: -6, high: 6, transform: logit, init: -2 }
     - { name: log_10_gam_v, dist: uniform, low: -3, high: 3, transform: logit, init: -1.0 }
     - { name: log_10_R, dist: uniform, low: 0.0, high: 4.0, transform: logit, init: 2.0 }
     - { name: Beta, dist: uniform, low: 0.0, high: 1.0, transform: logit, init: 0.5 }
     - { name: log_10_g, dist: uniform, low: 2.0, high: 4.0, transform: logit, init: 3.0 }
     - { name: f_hem, dist: delta, value: 0.25, transform: identity, init: 0.25 }

Madhusudhan & Seager (2009)
---------------------------

Three layers, `Madhusudhan & Seager (2009) <https://ui.adsabs.harvard.edu/abs/2009ApJ...707...24M/abstract>`_:

.. math::

   \begin{aligned}
   p_0 < p < p_1 &: \quad p = p_0 \, e^{a_1 (T - T_0)^{1/2}} \\
   p_1 < p < p_3 &: \quad p = p_2 \, e^{a_2 (T - T_2)^{1/2}} \\
   p > p_3 &: \quad T = T_3
   \end{aligned}

- ``T_ref`` is :math:`T_0`, the temperature at the top of the grid :math:`p_0`. :math:`T_2` and :math:`T_3` follow from
  continuity.
- ``a1`` and ``a2`` [K\ :sup:`-1/2`] are the :math:`\alpha_1` and :math:`\alpha_2` of the paper. Small values give a
  steep change of temperature with pressure.
- The profile is inverted for :math:`p_2 > p_1`. If the prior of ``log_10_P2`` is above that of ``log_10_P1``, all
  profiles are inverted.
- The kinks are smoothed over 0.7 dex in pressure, as in the paper.
- Profiles with :math:`p_3 < p_1`, :math:`p_1` above the top of the grid or temperatures below zero are rejected by the
  likelihood. NUTS needs a starting point that is not rejected.

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import MandS
   from exo_skryer.data_constants import bar

   # Create pressure grid
   nlev = 100
   p_bot = np.log10(100.0)
   p_top = np.log10(1e-6)
   p_lev = np.logspace(p_bot, p_top, nlev) * bar

   # Example parameters, without and with an inversion
   params = {"a1": 0.6, "a2": 0.3, "log_10_P1": -1.0, "log_10_P2": -2.0, "log_10_P3": 1.0, "T_ref": 900.0}
   params_inv = {"a1": 0.6, "a2": 0.3, "log_10_P1": -3.0, "log_10_P2": -1.0, "log_10_P3": 1.0, "T_ref": 1200.0}
   T_lev, T_lay = MandS(p_lev, params)
   T_lev_inv, T_lay_inv = MandS(p_lev, params_inv)

   # Plot
   fig, ax = plt.subplots(figsize=(10, 5))
   ax.semilogy(T_lev, p_lev/bar, c='mediumvioletred', label='no inversion')
   ax.semilogy(T_lev_inv, p_lev/bar, c='darkorange', label='inversion')
   ax.set_xlabel('Temperature [K]', fontsize=16)
   ax.set_ylabel('pressure [bar]', fontsize=16)
   ax.set_title('Madhusudhan & Seager (2009) T-p Profile', fontsize=14)
   ax.tick_params(labelsize=14)
   ax.legend(fontsize=12)
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_Tp: mands

   params:
     - { name: a1, dist: uniform, low: 0.05, high: 4.6, transform: logit, init: 0.6 }
     - { name: a2, dist: uniform, low: 0.05, high: 4.6, transform: logit, init: 0.3 }
     - { name: log_10_P1, dist: uniform, low: -4, high: 1, transform: logit, init: -1 }
     - { name: log_10_P2, dist: uniform, low: -4, high: 1, transform: logit, init: -2 }
     - { name: log_10_P3, dist: uniform, low: -2, high: 2, transform: logit, init: 1 }
     - { name: T_ref, dist: uniform, low: 500.0, high: 3000.0, transform: logit, init: 900.0 }
