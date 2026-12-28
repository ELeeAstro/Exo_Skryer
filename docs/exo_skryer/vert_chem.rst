*********
Chemistry
*********

The chemistry gives the volume mixing ratio (VMR) of each species in each layer, see `~exo_skryer.vert_chem`:

.. math::

  X_{i} = \frac{n_{i}}{n_{\rm tot}}

.. list-table::
   :header-rows: 1
   :widths: 22 44 34

   * - ``vert_chem``
     - Method
     - Needs
   * - ``constant_vmr``
     - constant VMRs
     - ``log_10_f_<species>``
   * - ``constant_vmr_clr``
     - constant VMRs, as centred log-ratios
     - ``clr_<species>`` or ``log_10_f_<species>``
   * - ``fastchem_grid_jax``, ``ce``
     - equilibrium, interpolated in a FastChem grid
     - grid file, ``M_to_H``, ``C_to_O``
   * - ``chemulator``
     - equilibrium, neural network emulator of FastChem
     - ``M_to_H``, ``C_to_O``
   * - ``rate_ce``
     - equilibrium, semi-analytic
     - ``data.nasa9``, ``M_to_H``, ``C_to_O``
   * - ``easychem_jax``
     - equilibrium, Gibbs free energies
     - ``data.nasa9``, species list, ``M_to_H``, ``C_to_O``
   * - ``atmodeller``
     - equilibrium with atmodeller
     - species list, ``M_to_H``, ``C_to_O``
   * - ``quench_approx``
     - FastChem grid with quenching
     - as ``fastchem_grid_jax``, ``log_10_Kzz``, ``log_10_g``
   * - ``file``
     - from a file
     - see ``profile`` in :doc:`yaml_configuration`

Metallicity and C/O
-------------------

``M_to_H`` is [M/H] in dex and ``C_to_O`` the number ratio. Solar abundances are from `Amarsi & Grevesse (2026)
<https://arxiv.org/abs/2608.23155>`_. ``physics.co_convention`` sets how carbon and oxygen follow from them:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - ``co_convention``
     - Oxygen
     - Carbon
   * - ``o_fixed`` (default)
     - solar times 10\ :sup:`[M/H]`
     - C/O times oxygen
   * - ``co_total``
     - (C + O) / (1 + C/O)
     - the rest of C + O

In ``co_total`` the sum C + O is solar times 10\ :sup:`[M/H]`. In ``o_fixed`` it grows with C/O. Compare with other
codes only in the same convention. FastChem grids are made for one of the two, and Chemulator always uses
``co_total``, with N and S included in the total.

Hydrogen and helium
-------------------

With the constant VMR schemes the rest of the atmosphere is H\ :sub:`2` and He, with the solar ratio of `Amarsi &
Grevesse (2026) <https://arxiv.org/abs/2608.23155>`_ (`Welbanks et al. 2021
<https://ui.adsabs.harvard.edu/abs/2021ApJ...913L..20W>`_):

.. math::

   X_{\rm H_2} = \frac{1 - \sum_{i} X_i}{1 + X_{\rm He}/X_{\rm H_2}},
   \quad \frac{X_{\rm He}}{X_{\rm H_2}} = 0.172

For ultra-hot planets atomic hydrogen can be added with the ratio :math:`f = X_{\rm H}/X_{\rm H_2}`. With
:math:`\epsilon_{\rm He}` = He/H = 0.086 and the rest of the atmosphere :math:`X_{\rm bg}`:

.. math::

   N_{\rm H} = \frac{X_{\rm bg}}{\frac{1+f}{2+f} + \epsilon_{\rm He}}, \quad
   X_{\rm H_2} = \frac{N_{\rm H}}{2 + f}, \quad
   X_{\rm H} = f X_{\rm H_2}, \quad
   X_{\rm He} = \epsilon_{\rm He} N_{\rm H}

The electron fraction :math:`n_{\rm e^-}/n_{\rm tot}` is a separate parameter. Both are needed for the free-free
opacity of H\ :sup:`-`:

.. code-block:: yaml

   params:
     - { name: log_10_H_over_H2, dist: uniform, low: -6, high: 0, transform: logit, init: -3 }
     - { name: log_10_ne_over_ntot, dist: uniform, low: -6, high: 0, transform: logit, init: -4 }

Constant VMR
------------

Each species that has an opacity needs a parameter ``log_10_f_<species>``.

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import Modified_Milne
   from exo_skryer.vert_chem import constant_vmr
   from exo_skryer.data_constants import bar

   nlev = 100
   p_bot = np.log10(100.0)
   p_top = np.log10(1e-4)
   p_lev = np.logspace(p_bot, p_top, nlev) * bar

   params_tp = {
       "T_int": 1200.0,
       "T_ratio": 0.333,
       "log_10_g": 4.5,
       "log_10_k_ir": -2.0,
       "log_10_p_t": 0.0,
       "beta": 0.55
   }
   T_lev, T_lay = Modified_Milne(p_lev, params_tp)
   p_lay = (p_lev[1:] - p_lev[:-1]) / np.log(p_lev[1:] / p_lev[:-1])

   species_order = ("H2O", "CO", "CO2", "CH4")
   chem_kernel = constant_vmr(species_order)
   params = {
       "log_10_f_H2O": -3.0,
       "log_10_f_CO": -4.0,
       "log_10_f_CO2": -8.0,
       "log_10_f_CH4": -6.0,
   }
   vmr_lay = chem_kernel(p_lay, T_lay, params, nlev - 1)

   fig, ax = plt.subplots(figsize=(10, 5))
   for key in ("H2O", "CO", "CO2", "CH4"):
       if key in vmr_lay:
           ax.semilogy(vmr_lay[key], p_lay / bar, label=key)
   ax.set_xlabel("VMR", fontsize=16)
   ax.set_ylabel("pressure [bar]", fontsize=16)
   ax.set_title("Constant VMR Chemistry", fontsize=14)
   ax.legend(fontsize=10)
   ax.set_xscale('log')
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_chem: constant_vmr

   params:
     - { name: log_10_f_H2O, dist: uniform, low: -9, high: -1, transform: logit, init: -3 }
     - { name: log_10_f_CO, dist: uniform, low: -9, high: -1, transform: logit, init: -4 }
     - { name: log_10_f_CO2, dist: uniform, low: -9, high: -1, transform: logit, init: -8 }
     - { name: log_10_f_CH4, dist: uniform, low: -9, high: -1, transform: logit, init: -6 }

Centred log-ratio
-----------------

``constant_vmr_clr`` samples the centred log-ratios of the VMRs, which are turned into VMRs with a softmax. They are
always positive and sum to 1, also for atmospheres with high metallicity. The parameters are ``clr_<species>``, or
``log_10_f_<species>`` which are converted.

.. code-block:: yaml

   physics:
     vert_chem: constant_vmr_clr

   params:
     - { name: clr_H2O, dist: uniform, low: -12.0, high: 2.0, transform: logit, init: -4.0 }
     - { name: clr_CO,  dist: uniform, low: -12.0, high: 2.0, transform: logit, init: -5.0 }
     - { name: clr_CH4, dist: uniform, low: -12.0, high: 2.0, transform: logit, init: -6.0 }

FastChem grid
-------------

``fastchem_grid_jax`` interpolates a grid of FastChem results in temperature, pressure, [M/H] and C/O. The VMRs and mean
molecular weight are interpolated in log space, with a monotone cubic (``pchip``) or ``linear``.

The grids are not in the repository. Download them from the `opacity collection
<https://drive.google.com/drive/folders/1qmTAwizPOZATYvrOeXSDHTKKhxpi-LKA?usp=drive_link>`__ or make one with
``FastChem/Generate_FastChem_grid.py``. ``MH_CO`` grids are for ``o_fixed``, ``MH_COtot`` grids for ``co_total``.
Grids with ``cond`` in the name include condensation, those with ``gas`` do not.

.. code-block:: yaml

   physics:
     vert_chem: fastchem_grid_jax

   fastchem_grid_jax:
     grid_path: ../../FastChem/fastchem_grid_MH_CO_gas_AG26_log10.zarr.zip
     solver:
       mode: vmap         # vmap | scan
       interp: pchip      # pchip | linear
     bounds:
       mode: clip         # hold the edge values outside the grid
     species_map:
       # CO: C1O1         # only if the names in the grid are different

   params:
     - { name: M_to_H, dist: uniform, low: -1.0, high: 2.0, transform: logit, init: 0.0 }
     - { name: C_to_O, dist: uniform, low: 0.1, high: 1.5, transform: logit, init: 0.55 }

The opacity of H\ :sup:`-` needs ``H-`` in the grid for bound-free, and ``H`` and ``e-`` for free-free.

Chemulator
----------

`Chemulator <https://gitlab.com/enasedkin/chemulator>`_ is a neural network emulator of FastChem with local condensation
(de Regt et al., `doi:10.5281/zenodo.24343471 <https://doi.org/10.5281/zenodo.24343471>`_). It comes with Exo Skryer and
needs no other files.

.. code-block:: yaml

   physics:
     vert_chem: chemulator

   chemulator:            # optional
     model: default       # or the path of another Chemulator model
     s_to_o: 0.02291      # used without a parameter S_to_O
     n_to_o: 0.13804      # used without a parameter N_to_O
     clamp: true          # hold the inputs at the edge of the training range
     source: bundled      # bundled | installed

   params:
     - { name: M_to_H, dist: uniform, low: -2.0, high: 2.5, transform: logit, init: 0.0 }
     - { name: C_to_O, dist: uniform, low: 0.0631, high: 1.995, transform: logit, init: 0.55 }

.. list-table:: Training range
   :widths: 50 50

   * - Temperature
     - 50 to 4500 K
   * - Pressure
     - 1e-6 to 1e3 bar
   * - [M/H]
     - -2 to 2.5
   * - C/O
     - 0.063 to 2.0
   * - S/O and N/O
     - 0.001 to 0.32

RATE
----

The semi-analytic scheme of `Cubillos et al. (2019)
<https://ui.adsabs.harvard.edu/abs/2019ApJ...872..111C/abstract>`_, converted to JAX from `rate
<https://github.com/pcubillos/rate>`_. Na and K are added at solar abundance times 10\ :sup:`[M/H]`.

.. plot::
   :include-source:

   import numpy as np
   import matplotlib.pyplot as plt
   from pathlib import Path
   from exo_skryer.chem_rate_jax import load_nasa9_cache
   from exo_skryer.vert_Tp import Modified_Milne
   from exo_skryer.vert_chem import CE_rate_jax
   from exo_skryer.data_constants import bar

   try:
       root = Path(__file__).resolve().parent
   except NameError:
       root = Path.cwd().resolve()
   for _ in range(5):
       if (root / "NASA9").is_dir():
           break
       root = root.parent
   load_nasa9_cache(str(root / "NASA9"))

   nlev = 100
   p_bot = np.log10(1000.0)
   p_top = np.log10(1e-8)
   p_lev = np.logspace(p_bot, p_top, nlev) * bar

   params_tp = {
       "T_int": 1200.0,
       "T_ratio": 0.333,
       "log_10_g": 4.5,
       "log_10_k_ir": -2.0,
       "log_10_p_t": 0.0,
       "beta": 0.55
   }
   T_lev, T_lay = Modified_Milne(p_lev, params_tp)
   p_lay = (p_lev[1:] - p_lev[:-1]) / np.log(p_lev[1:] / p_lev[:-1])

   params = {"M_to_H": 0.0, "C_to_O": 0.55}
   vmr_lay = CE_rate_jax(p_lay, T_lay, params, nlev - 1)

   fig, ax = plt.subplots(figsize=(10, 5))
   for key in ("H2O", "CO", "CH4", "NH3", "HCN", "CO2"):
       if key in vmr_lay:
           ax.semilogy(vmr_lay[key], p_lay / bar, label=key)
   ax.set_xlabel("VMR", fontsize=16)
   ax.set_ylabel("pressure [bar]", fontsize=16)
   ax.set_title("CE Chemistry (RateJAX)", fontsize=14)
   ax.legend(fontsize=10)
   ax.set_xscale('log')
   ax.invert_yaxis()
   plt.tight_layout()

.. code-block:: yaml

   physics:
     vert_chem: rate_ce

   params:
     - { name: M_to_H, dist: uniform, low: -1.0, high: 2.0, transform: logit, init: 0.0 }
     - { name: C_to_O, dist: uniform, low: 0.1, high: 1.5, transform: logit, init: 0.55 }

easychem
--------

``easychem_jax`` minimises the Gibbs free energy with element potentials. Each species needs a file ``<species>.txt`` in
the ``data.nasa9`` folder.

.. code-block:: yaml

   data:
     nasa9: ../../NASA9

   physics:
     vert_chem: easychem_jax

   easychem_jax:
     species: [H2O, CO, CO2, CH4, NH3, HCN, H2, He]
     elements: [H, He, C, N, O]
     e_ref: H             # reference element
     p0_bar: 1.0          # reference pressure [bar]
     solver:
       mode: scan         # scan starts from the layer below, vmap solves all layers together
       max_steps: 64
       tol: 1.0e-11
       throw: false       # stop with an error if a layer is not solved

   params:
     - { name: M_to_H, dist: uniform, low: -1.0, high: 2.0, transform: logit, init: 0.0 }
     - { name: C_to_O, dist: uniform, low: 0.1, high: 1.5, transform: logit, init: 0.55 }

atmodeller
----------

Gas phase equilibrium with ``atmodeller`` version 2.1 or later. H and He are solar, the other elements are solar times
10\ :sup:`[M/H]`. Species have the suffix ``_g`` in the network. There is no condensation.

A layer without a solution after ``max_starts`` attempts returns NaN, and the likelihood rejects that point.

.. code-block:: yaml

   physics:
     vert_chem: atmodeller

   atmodeller:
     species_network:
       - H2O_g
       - CO_g
       - CO2_g
       - CH4_g
       - NH3_g
       - H2_g
       - H_g
       - He_g
     solver:              # optional, atmodeller defaults otherwise
       max_starts: 5        # attempts per layer (atmodeller 1.x name: multistart)
       atol: 1.0e-5
       rtol: 1.0e-5
       max_steps: 128

   params:
     - { name: M_to_H, dist: uniform, low: -1.0, high: 2.0, transform: logit, init: 0.0 }
     - { name: C_to_O, dist: uniform, low: 0.1, high: 1.5, transform: logit, init: 0.55 }

Quenching
---------

``quench_approx`` starts from the FastChem grid and freezes the VMR of a species above the pressure where the chemical
timescale is equal to the mixing timescale

.. math::

   \tau_{\rm mix} = \frac{H^{2}}{K_{\rm zz}}

The chemical timescales are from Zahnle & Marley (2014), for CO, CH\ :sub:`4`, CO\ :sub:`2`, NH\ :sub:`3` and HCN. Other
species in the list give an error. The timescales of CO, CH\ :sub:`4` and HCN scale with metallicity as
:math:`m^{-0.7}`, with :math:`m = 10^{\rm [M/H]}` from ``M_to_H``.

Above the quench point of CO, CO\ :sub:`2` follows the equilibrium with the quenched CO up to its own quench point
(Wogan et al. 2025).

.. code-block:: yaml

   physics:
     vert_chem: quench_approx

   fastchem_grid_jax:
     grid_path: ../../FastChem/fastchem_grid_MH_CO_gas_AG26_log10.zarr.zip

   quench_approx:
     quench_species: [CO, CO2, CH4, NH3, HCN]

   params:
     - { name: M_to_H, dist: uniform, low: -1.0, high: 2.0, transform: logit, init: 0.0 }
     - { name: C_to_O, dist: uniform, low: 0.1, high: 1.5, transform: logit, init: 0.55 }
     - { name: log_10_Kzz, dist: uniform, low: 5.0, high: 11.0, transform: logit, init: 8.0 }
     - { name: log_10_g, dist: uniform, low: 2.0, high: 5.5, transform: logit, init: 4.5 }
