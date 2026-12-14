***********************
Chemistry Schemes
***********************

The vertical chemistry routines calculate the volume mixing ratio (VMR) of each species, as defined as the fraction of the local total number density of the atmosphere.

Exo Skryer provides several vertical chemistry calculation functions in the `~exo_skryer.vert_chem` module.


.. math::

  X_{i} = \frac{n_{i}}{n_{\rm tot}}

Several schemes are included in Exo Skryer, from simple constant profiles to chemical equilibrium to quenching timescale approximation.
In many schemes we assume an H\ :sub:`2`-He dominated atmosphere, forcing the total VMR to satisfy

.. math::

  \sum_{i}X_{i} = 1

For table-interpolated chemistry (``fastchem_grid_jax``), returned species are
the mapped active-opacity set, and VMRs are used directly from the CE table
without additional renormalization in ``vert_chem``.

Background Gas: H\ :sub:`2` and He Filling
-------------------------------------------

After all trace-species VMRs :math:`X_i` are determined, the remaining fraction of the atmosphere
is filled with H\ :sub:`2` and He following the scheme of `Welbanks et al. (2021) <https://ui.adsabs.harvard.edu/abs/2021ApJ...913L..20W>`_,
ensuring :math:`\sum_i X_i = 1`:

.. math::

   X_{\rm H_2}
   = \frac{1 - \displaystyle\sum_{i,\,i \neq {\rm He,\,H_2}}^{n} X_i}
          {1 + \dfrac{X_{\rm He}}{X_{\rm H_2}}},
   \qquad
   X_{\rm He} = X_{\rm H_2}\,\frac{X_{\rm He}}{X_{\rm H_2}},

where the He to H\ :sub:`2` ratio is fixed at the solar value from
`Amarsi & Grevesse (2026) <https://arxiv.org/abs/2608.23155>`_:

.. math::

   \frac{X_{\rm He}}{X_{\rm H_2}} = 0.172.

Atomic H and Free-Electron Fraction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For ultra-hot Jupiter atmospheres where H\ :sub:`2` dissociation is significant, the filling
scheme can be extended to include atomic H. A H/H\ :sub:`2` VMR ratio is defined as a
retrievable quantity

.. math::

   f = \frac{X_{\rm H}}{X_{\rm H_2}},

with the background filler fraction

.. math::

   X_{\rm bg} = 1 - \sum_{i,\,i \neq {\rm He,\,H_2,\,H}}^{n} X_i,

and the solar He/H ratio from `Amarsi & Grevesse (2026) <https://arxiv.org/abs/2608.23155>`_:

.. math::

   \epsilon_{\rm He} = \frac{{\rm He}}{{\rm H}} = 0.086.

Defining :math:`N_{\rm H}` as the dimensionless abundance of hydrogen nuclei in the filler,

.. math::

   N_{\rm H} = \frac{X_{\rm bg}}{\dfrac{1+f}{2+f} + \epsilon_{\rm He}},

the H\ :sub:`2`, H, and He VMRs are then

.. math::

   X_{\rm H_2} = \frac{N_{\rm H}}{f + 2},
   \qquad
   X_{\rm H}   = f\,X_{\rm H_2},
   \qquad
   X_{\rm He}  = \epsilon_{\rm He}\,N_{\rm H}.

Note that in certain circumstances :math:`X_{\rm H} > X_{\rm H_2}`, which should be taken
into account when setting prior bounds for the H/H\ :sub:`2` ratio.

This scheme is combined with a free-electron number density fraction :math:`f_{\rm e^-}` as a
separate retrieved parameter,

.. math::

   f_{\rm e^-} = \frac{n_{\rm e^-}}{n_{\rm tot}},

where :math:`n_{\rm e^-}` [cm\ :sup:`-3`] is the electron number density and
:math:`n_{\rm tot}` [cm\ :sup:`-3`] the total background gas number density.
Together, the H/H\ :sub:`2` and :math:`f_{\rm e^-}` parameters enable a consistent
recovery of H\ :sup:`-` free--free opacity, an important continuum source in
ultra-hot Jupiter atmospheres.

.. code-block:: yaml

   params:
     - { name: log_10_H_over_H2, dist: uniform, low: -6, high: 0, transform: logit, init: -3 }
     - { name: log_10_ne_over_ntot, dist: uniform, low: -6, high: 0, transform: logit, init: -4 }

Constant VMR
------------

The constant VMR profile assumes a constant value for each species as given by the sampled (or delta) parameter, log_10_f_x.

.. math::

  X_{i} = X_{\rm const} 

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

**Example YAML Configuration:**

.. code-block:: yaml

   physics:
     vert_chem: constant_vmr

   params:
     - { name: log_10_f_H2O, dist: uniform, low: -9, high: -1, transform: logit, init: -3 }
     - { name: log_10_f_CO, dist: uniform, low: -9, high: -1, transform: logit, init: -4 }
     - { name: log_10_f_CO2, dist: uniform, low: -9, high: -1, transform: logit, init: -8 }
     - { name: log_10_f_CH4, dist: uniform, low: -9, high: -1, transform: logit, init: -6 }


Constant VMR (CLR Parameterization)
-----------------------------------

``constant_vmr_clr`` parameterizes composition in centered-log-ratio (CLR)
space and applies a softmax transform so trace-species plus filler are always
non-negative and normalized.

Aliases: ``constant_clr``, ``clr``.

This scheme supports two parameter styles:

* native CLR parameters: ``clr_<species>``
* standard abundance parameters: ``log_10_f_<species>``

When ``log_10_f_*`` is provided, Exo Skryer converts those values to CLR
coordinates internally before applying the softmax transform.

**Example YAML Configuration:**

.. code-block:: yaml

   physics:
     vert_chem: constant_vmr_clr

   params:
     - { name: clr_H2O, dist: uniform, low: -12.0, high: 2.0, transform: logit, init: -4.0 }
     - { name: clr_CO,  dist: uniform, low: -12.0, high: 2.0, transform: logit, init: -5.0 }
     - { name: clr_CH4, dist: uniform, low: -12.0, high: 2.0, transform: logit, init: -6.0 }

**Alternative (log10 VMR inputs, internally converted to CLR):**

.. code-block:: yaml

   physics:
     vert_chem: constant_vmr_clr

   params:
     - { name: log_10_f_H2O, dist: uniform, low: -12.0, high: -1.0, transform: logit, init: -4.0 }
     - { name: log_10_f_CO,  dist: uniform, low: -12.0, high: -1.0, transform: logit, init: -5.0 }
     - { name: log_10_f_CH4, dist: uniform, low: -12.0, high: -1.0, transform: logit, init: -6.0 }


Chemical Equilibrium with rate JAX
----------------------------------

We can also use the semi-analytical chemical equilibrium scheme, Reliable Analytic Thermochemical Equilibrium (rate), from `Cubillos et al (2019) <https://ui.adsabs.harvard.edu/abs/2019ApJ...872..111C/abstract>`_.
This was converted into JAX compatible python from the original python code found on `GitHub <https://github.com/pcubillos/rate>`_.
N is solar (Amarsi & Grevesse 2026) times ``10**M_to_H``; C and O follow ``physics.co_convention``
(default ``o_fixed``, as FastChem and VULCAN: O solar times ``10**M_to_H`` and C ``C_to_O`` times O;
``co_total``: the scaled solar C + O total split by ``C_to_O``); Na and K
are added at solar times ``10**M_to_H`` per H atom (converted to volume mixing ratios with the H atoms
per molecule of the solution).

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

**Example YAML Configuration:**

.. code-block:: yaml

   physics:
     vert_chem: CE_rate_jax

   params:
     - { name: M_to_H, dist: uniform, low: -1.0, high: 2.0, transform: logit, init: 0.0 }
     - { name: C_to_O, dist: uniform, low: 0.1, high: 1.5, transform: logit, init: 0.55 }


Chemical Equilibrium with FastChem 5D Grid Interpolation
---------------------------------------------------------

This backend interpolates a precomputed FastChem grid over
``(temperature, pressure, M_to_H, C_to_O)`` using JAX
``RegularGridInterpolator``.

Interpolation is performed in log-space coordinates
``(log10(T), log10(P), M/H[dex], log10(C/O))`` for both legacy linear NPZ
grids and log10 NPZ grids. VMR and MMW tables are interpolated in log10 space
and converted back to linear values.

The grid fixes the C/O convention: ``FastChem/Generate_FastChem_grids_v2.py --kind MH_CO``
builds ``o_fixed`` grids (C = C/O times the scaled O; the default convention, as FastChem and
VULCAN) and ``--kind MH_COtot`` ``co_total`` ones (the scaled C + O total split by C/O); ``--log-co-min -2`` extends the
C/O axis down to 0.01. The grid's convention is checked against ``physics.co_convention``.

The interpolation is tensor-product PCHIP (monotone piecewise-cubic Hermite) by
default, set with ``fastchem_grid_jax.solver.interp``: ``pchip`` (default) or
``linear``. PCHIP does not overshoot and has continuous first derivatives (smooth
gradients for gradient-based samplers).

The chemistry key is ``fastchem_grid_jax`` (aliases: ``ce_fastchem_grid``,
``fastchem_ce_grid``). Legacy ``ce`` / ``fastchem_jax`` aliases are also
supported and route to this backend.

When ``physics.opac_special`` enables H\ :sup:`-` continuum:

* bf requires mapped ``H-`` in the CE grid
* ff requires mapped ``H`` and ``e-`` in the CE grid

Initialization raises if required species are missing.

The backend also provides interpolated mean molecular weight to the ``vert_mu``
stage via an internal cache key (used automatically by ``vert_mu: dynamic`` and
``vert_mu: auto``).

**Example YAML Configuration:**

.. code-block:: yaml

   physics:
     vert_chem: fastchem_grid_jax

   fastchem_grid_jax:
     grid_path: ../../FastChem/fastchem_grid_MH_CO_gas_AG26_log10.zarr.zip
     solver:
       mode: vmap
       interp: pchip      # default; or linear
     bounds:
       mode: clip
     species_map:
       # Optional per-species mapping override
       # CO: C1O1


Chemical Equilibrium with Atmodeller
------------------------------------

This backend solves equilibrium chemistry with ``atmodeller`` (version 2.1 or later) using an
explicit network of gas species.

The chemistry key is ``atmodeller``.

Element budgets: H and He are solar and fixed; every other element of the network is solar
(Amarsi & Grevesse 2026) times ``10**M_to_H``; C and O then follow ``physics.co_convention``
(default ``o_fixed``, as FastChem and VULCAN: carbon is ``C_to_O`` times that oxygen;
``co_total``: the scaled C + O total split by ``C_to_O``). Every element of the Amarsi & Grevesse (2026) table has a solar value
(``exo_skryer.vert_chem.SOLAR_AG26``), so the network may use any gas species atmodeller has
thermodynamic data for (e.g. ``SiO_g``, ``TiO_g``, ``Fe_g``, ``Mg_g``, ``H2S_g``, ``HCl_g``, ``Ne_g``,
``Ar_g``; not VO, PH3, KCl or NaCl). The network is gas only: no condensation, so refractory
species keep their full budget. Species are returned under their names without ``_g`` (``NH3``, ``HCN``). Each layer
starts from atmodeller's element-potential guess; a layer that is not solved after
``max_starts`` attempts is returned as NaN, so the likelihood rejects that point.

**Example YAML Configuration:**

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


Chemical Equilibrium with Element Potentials JAX
------------------------------------------------

This backend solves thermochemical equilibrium from NASA-9 Gibbs free energies
using the element-potentials formulation (Lagrange multipliers on element budgets).

The chemistry kernel key is ``easychem_jax`` (alias: ``easychem``). Species are configured explicitly in a dedicated
YAML block, and all listed species must exist as ``<species>.txt`` files in
``data.nasa9``.

Solver mode can be configured:

* ``scan``: warm-starts layer-to-layer (typically more robust)
* ``vmap``: cold-start parallel solves (often faster on GPU)

**Example YAML Configuration:**

.. code-block:: yaml

   physics:
     vert_chem: easychem_jax

   easychem_jax:
     species: [H2O, CO, CO2, CH4, NH3, HCN, H2, He]
     elements: [H, He, C, N, O]
     e_ref: H
     p0_bar: 1.0
     solver:
       mode: scan
       max_steps: 64
       tol: 1.0e-11
       throw: false
       prefer_chord: true

   params:
     - { name: M_to_H, dist: uniform, low: -1.0, high: 2.0, transform: logit, init: 0.0 }
     - { name: C_to_O, dist: uniform, low: 0.1, high: 1.5, transform: logit, init: 0.55 }


Chemical Equilibrium with Chemulator
------------------------------------

``vert_chem: chemulator`` (alias ``ce_chemulator``) takes the equilibrium VMRs and mean molecular
weight from `Chemulator <https://gitlab.com/enasedkin/chemulator>`_, a neural-network emulator of
FastChem 4.0.4 with local condensation (de Regt et al., doi:10.5281/zenodo.24343471). It is bundled
with Exo Skryer (``emulators.chemulator``, including the trained model), so no separate
install or grid file is needed, and it runs on CPU, NVIDIA and AMD GPUs.

The composition follows Chemulator's convention: all metals scale with ``M_to_H`` [dex], and C, N,
O and S keep their scaled solar total while C/O, S/O and N/O take the given absolute ratios.
``M_to_H`` and ``C_to_O`` are required; ``S_to_O`` and ``N_to_O`` are optional parameters
(otherwise the values in the ``chemulator`` block). Inputs outside the training domain
(T = 50-4500 K, P = 1e-6-1e3 bar, [M/H] = -2 to 2.5, C/O = 0.063-2.0, S/O and N/O = 0.001-0.32)
are clamped to its edge when ``clamp`` is true.

.. code-block:: yaml

   physics:
     vert_chem: chemulator

   chemulator:            # optional
     model: default       # or a path to another Chemulator .npz model
     s_to_o: 0.02291      # default (AG26 solar); used when there is no S_to_O parameter
     n_to_o: 0.13804      # default (AG26 solar); used when there is no N_to_O parameter
     clamp: true
     source: bundled      # or installed: use an installed upstream chemulator package

   params:
     - { name: M_to_H, dist: uniform, low: -2.0, high: 2.5, transform: logit, init: 0.0 }
     - { name: C_to_O, dist: uniform, low: 0.0631, high: 1.995, transform: logit, init: 0.55 }


Quenching Timescale Approximation 
-----------------------------------

The FastChem grid is not part of the repository. Download it from the CE grid
collection (see Getting Started) or generate it with
``FastChem/Generate_FastChem_grids_v2.py --kind MH_CO --cond 0``:

.. code-block:: python

   import numpy as np
   import matplotlib.pyplot as plt
   from exo_skryer.vert_Tp import Modified_Milne
   from exo_skryer.vert_chem import (
       load_fastchem_grid_cache,
       load_quench_approx_cache,
       quench_approx,
   )
   from exo_skryer.data_constants import bar

   load_fastchem_grid_cache(
       "FastChem/fastchem_grid_MH_CO_gas_AG26_log10.zarr.zip",
       ["H2O", "CO", "CH4", "NH3", "HCN", "CO2", "H2", "He"],
       {"mode": "vmap"},
   )
   load_quench_approx_cache(["CO", "CO2", "CH4", "NH3", "HCN"])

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

   params = {"M_to_H": 0.0, "C_to_O": 0.55, "log_10_Kzz": 8.0, "log_10_g": 4.5}
   vmr_lay = quench_approx(p_lay, T_lay, params, nlev - 1)

   fig, ax = plt.subplots(figsize=(10, 5))
   for key in ("H2O", "CO", "CH4", "NH3", "HCN", "CO2"):
       if key in vmr_lay:
           ax.semilogy(vmr_lay[key], p_lay / bar, label=key)
   ax.set_xlabel("VMR", fontsize=16)
   ax.set_ylabel("pressure [bar]", fontsize=16)
   ax.set_title("Quench Approx Chemistry", fontsize=14)
   ax.legend(fontsize=10)
   ax.set_xscale('log')
   ax.invert_yaxis()
   plt.tight_layout()

**Example YAML Configuration:**

.. code-block:: yaml

   physics:
     vert_chem: quench_approx

   params:
     - { name: M_to_H, dist: uniform, low: -1.0, high: 2.0, transform: logit, init: 0.0 }
     - { name: C_to_O, dist: uniform, low: 0.1, high: 1.5, transform: logit, init: 0.55 }
     - { name: log_10_Kzz, dist: uniform, low: 5.0, high: 11.0, transform: logit, init: 8.0 }
     - { name: log_10_g, dist: uniform, low: 2.0, high: 4.0, transform: logit, init: 3.0 }
  
