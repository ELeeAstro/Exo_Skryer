.. _gettingstarted:

***************
Getting started
***************

This guide assumes you have already completed the :doc:`install` steps.

Why Exo Skryer?
---------------

Contemporary retrieval frameworks for sub-stellar atmospheres have numerous requirements to fulfill to be useful tools for analysis and scientific discovery:

* Robust parameter estimation
* Statistically consistent Bayesian evidence comparison
* Fast completion times
* Flexibility and scalability
* Physically interpretable results

In the era of JWST where medium resolution, large wavelength range coverage observational data is available, 
retrieval results have now become a standard methodology to publish alongside new observational data.
Retrieval models for high spectral resolution data are also being developed, which will become boosted by the near-future operation of the ELT.

Exo Skryer attempts to solve computational issues associated with in-depth retrieval modelling, without using excessive amounts of high performance computing (HPC) power.
Exo Skryer uses the JAX extension to Python to accelerate both the sampling and forward model evaluations, enabling efficient, scalable operation on CPUs and GPUs.
This enables complex retrieval modelling to be performed in good time on desktop computers with a GPU.

A simple, online app can help you get an initial YAML configuration file started:
`Exo Skryer YAML configuration tool <https://exoskryer.streamlit.app/>`__


The current version of Exo Skryer offers the following nested sampling options:

* pymultinest 
* dynesty 
* JAXNS 
* ultranest (experimental) 
* blackjax-ns (experimental)
* nautilus (experimental)

As well as two NUTS MCMC samplers:

* numpyro 
* blackjax 

Opacity data
------------

Some input correlated-k tables, opacity sampled tables and CIA tables can be found at the following:
`Exo Skryer opacity collection <https://drive.google.com/drive/folders/1qmTAwizPOZATYvrOeXSDHTKKhxpi-LKA?usp=drive_link>`__

Where I have prepared ``.zarr.zip`` archives for each opacity source.
Zarr is the standard format for Exo Skryer: it is fast, supports parallel reads, and scales well.

.. note::
    Always use the ``.zarr.zip`` form in YAML configs — it is a single portable file and works on all platforms without needing an unpacked directory store.
    You do NOT need to unpack the zip files! 

Exo Skryer can also use the TauREX (opacity sampling mode) and petitRADTRANS (correlated-k mode) tables available from the `ExoMol website <https://www.exomol.com/>`__

Your first forward model (transmission)
---------------------------------------

Before running a full retrieval, it is useful to generate a single forward model spectrum to check that the configuration is sensible and produces a reasonable output.
The ``experiments/forward_model_trans`` directory contains a ready-to-run transmission forward model example.

The key difference from a retrieval configuration is that **all parameters use** ``dist: delta`` with explicit values, so no sampling is performed.
The ``sampling`` section is omitted entirely.

From the repository root, run::

    cd experiments/forward_model_trans
    python run_forward_model.py --config forward_config.yaml

.. note::
    Make sure that the forward_config.yaml file points to the correct (relative) path to the line opacity, cia and wavelength data in the opac: section, for example.

.. code-block:: yaml

   wl_master: ../../opac_data/ck/wl_ck_R250.txt

   line:
     - {species: H2O, path: ../../opac_data/ck/H2O_ck_R250.zarr.zip}
     - {species: Na, path: ../../opac_data/ck/Na_ck_R250.zarr.zip}
     - {species: K, path: ../../opac_data/ck/K_ck_R250.zarr.zip}

   cia:
     - {species: H2-H2, path: ../../opac_data/cia/H2-H2_2011.zarr.zip}
     - {species: H2-He, path: ../../opac_data/cia/H2-He_2011.zarr.zip}

This will produce a high-resolution spectrum file ``forward_spectrum_highres.txt`` containing two columns: wavelength (um) and transit depth.

If you also want the spectrum convolved to an observational bandpass, pass the ``--obs`` flag with a path to an observational data file::

    python run_forward_model.py --config forward_config.yaml --obs ../../obs_data/WASP-107b_JWST.txt

This additionally produces ``forward_spectrum_binned.txt`` with three columns: wavelength (um), half bin width (um), and transit depth.

To plot the output spectrum::

    python plot_spectrum.py --spectrum forward_spectrum_highres.txt

Or with an observational data overlay::

    python plot_spectrum.py --spectrum forward_spectrum_binned.txt --obs ../../obs_data/WASP-107b_JWST.txt

The example ``forward_config.yaml`` uses a Guillot temperature-pressure profile, correlated-k opacities at R=250, constant VMR chemistry with H2O, CO2, CO and CH4, and an exponential decay cloud with F18 opacity.
To adjust the model, simply edit the parameter values in the ``params`` section of the YAML file and re-run.

.. note::
   When ``data.obs`` is set to ``None`` in the config (the default), only the high-resolution spectrum is produced.
   The ``--obs`` CLI flag overrides this setting.


Your first forward model (emission)
------------------------------------

The ``experiments/forward_model_em`` directory provides an emission forward model example configured for a brown dwarf, outputting the absolute planetary flux.

From the repository root, run::

    cd experiments/forward_model_em
    python run_forward_model.py --config forward_config.yaml

This produces ``forward_spectrum_highres.txt`` with two columns: wavelength (um) and flux (erg s\ :sup:`-1` cm\ :sup:`-2` cm\ :sup:`-1`).

To plot the emission spectrum::

    python plot_spectrum.py --spectrum forward_spectrum_highres.txt

The example ``forward_config.yaml`` uses:

* ``rt_scheme: emission_1d`` with ``emission_mode: brown_dwarf`` and the ``eaa`` emission solver
* A modified Milne temperature-pressure profile (``vert_Tp: Modified_Milne``) with parameters ``T_int``, ``T_ratio``, ``log_10_k_ir``, ``log_10_p_t`` and ``beta``
* Gravity-consistent altitude grid (``vert_alt: hypsometric_variable_g_pref``) using the mass parameter ``M_p``
* Correlated-k opacities at R=250 with H2O, CO, CH4, NH3, Na and K
* Distance parameter ``D`` (parsecs) for absolute flux scaling: :math:`F = (R_0 / D)^2 \times I_{\rm TOA}`

.. note::
   In brown dwarf mode, ``R_s`` is set to 0.0 (unused) and the output is absolute flux rather than a planet-to-star flux ratio.


Your first retrieval model
--------------------------

The "experiments/HD209_Barstow_2020_trans_setup" provides a first taste of how to use Exo Skryer, performing a first retrieval model, as well as postprocessing, testing individual functions and other things.
From the repository root, run the example HD 209458b retrieval model::

    cd experiments/HD209_Barstow_2020_trans_setup
    python -u -m exo_skryer.run_retrieval --config retrieval_config.yaml

Where the model will read the YAML file after the --config flag, which contains the full information to run the retrieval model.
The default will use the nautilus sampler with 250 live points which ensures decent posterior plots with a fast completion time.

.. note::
    Make sure that the retrieval_config.yaml file points to the correct (relative) path to the line opacity, cia and wavelength data in the opac: section, for example (with the zarr opacity files).

.. code-block:: yaml

   wl_master: ../../opac_data/ck/wl_ck_R250.txt

   line:
     - {species: H2O, path: ../../opac_data/ck/H2O_ck_R250.zarr.zip}
     - {species: Na, path: ../../opac_data/ck/Na_ck_R250.zarr.zip}
     - {species: K, path: ../../opac_data/ck/K_ck_R250.zarr.zip}

   cia:
     - {species: H2-H2, path: ../../opac_data/cia/H2-H2_2011.zarr.zip}
     - {species: H2-He, path: ../../opac_data/cia/H2-He_2011.zarr.zip}


After completion (around 10 minutes), the code will output both the nautilus_checkpoint.hdf5 file and posterior.nc (ArviZ format) files which can then be used to post-process the retrieval results.

.. note::
    Paths in the config (data, opacities) are relative to the config file. A config named ``retrieval_config.yaml`` writes its outputs next to itself; a setup with several model variants keeps them side by side as ``retrieval_<name>.yaml``, and each writes its outputs to its own ``<name>/`` folder (e.g. ``experiments/HD209_JWST_trans_1_5D_setup/retrieval_rcb_1p5D_agn.yaml`` -> ``rcb_1p5D_agn/posterior.nc``), so runs never share a checkpoint. The plotting scripts take the same ``--config`` and read from that folder.

For every sampler, posterior.nc holds the posterior samples in its ``posterior`` group and the log-likelihood of each sample in ``sample_stats.log_likelihood`` (same chain/draw shape), computed after sampling with the same likelihood the samplers use (Gaussian with jitter and instrument offsets). Parameters integrated out of the likelihood (``marginalise: true`` on ``c`` or ``offset_<group>``) are drawn back for every sample first, so they appear in ``posterior`` like sampled ones and the log-likelihood is evaluated at those draws. The largest value is also stored as the ``max_log_likelihood`` attribute, alongside the evidence (``logZ``) for the nested and SMC samplers. Those samplers also write the evidence summary (``logZ``, ``logZ_err``, ``ESS``, ``max_log_likelihood``, ``median_log_likelihood``) to evidence.json, next to their own native output files; the same keys are attributes of posterior.nc. For the nested and SMC samplers ``ESS`` is the effective sample size of the importance weights; for NUTS, which has no evidence, posterior.nc stores the smallest arviz bulk (``ESS``) and tail (``ESS_tail``) ESS over the sampled parameters. The re-scoring evaluates one sample at a time (or the sampler's ``batch_size``, when it has one) and is announced on screen; it typically takes a few minutes::

  import arviz as az
  idata = az.from_netcdf("posterior.nc")
  log_like = idata.sample_stats["log_likelihood"].values   # (chains, draws)
  best = idata.attrs["max_log_likelihood"]


The traditional corner plot can be plotted through the script::

  python posterior_corner.py --config retrieval_config.yaml

With additional options, such mapping LaTeX label formatting and positioning of the variables through corner_config.yaml, where non-present parameters are not plotted::

  python posterior_corner.py --config retrieval_config.yaml --label-map corner_config.yaml

Or presenting kernel density estimates instead of histograms::

  python posterior_corner.py --config retrieval_config.yaml --label-map corner_config.yaml --kde-diag

You can also try plotting all the unweighted nautilus samples with::

  python posterior_nautilus.py --config retrieval_config.yaml

Best-fit median models for transmission spectra models can be produced using::

  python bestfit_plot.py --config retrieval_config.yaml

or for emission spectra models::

  python bestfit_em_plot.py --config retrieval_config.yaml

To plot full resolution spectra, set ``full_grid: true`` in the YAML file.

The temperature-pressure (T-p) profile can be plotted using::

  python T_p_plot.py --config retrieval_config.yaml


Try a simple chemical equilibrium (CE) run using semi-analytic CE calculations
------------------------------------------------------------------------------

We can now try assuming chemical equilibrium using the analytic chemistry scheme of 

For this, we change the vert_chem scheme to rate_jax and now sample a C/O and M/H ratio, rather than individual gas species

.. code-block:: yaml

  vert_chem: rate_jax

  params:
    - {name: M_to_H, dist: uniform, low: -2.0, high: 3.0, transform: logit, init: 0.0}    # metallicity [dex]
    - {name: C_to_O, dist: uniform, low: 0.1, high: 2.0,  transform: logit, init: 0.55}  # carbon-to-oxygen ratio


Try the FastChem 5D interpolation chemistry backend
---------------------------------------------------

You can also run CE chemistry by interpolating a precomputed FastChem 5D grid.

Download CE grids from:
`Exo Skryer CE grid collection <https://drive.google.com/drive/folders/1qmTAwizPOZATYvrOeXSDHTKKhxpi-LKA?usp=drive_link>`__

Then place the downloaded grid file in your project (for example
``FastChem/fastchem_grid_MH_CO_gas_AG26_log10.zarr.zip``) and update the retrieval YAML:

.. code-block:: yaml

  physics:
    vert_chem: fastchem_grid_jax
    vert_mu: dynamic  # or auto, to use interpolated mean molecular weight

  params:
    - {name: M_to_H, dist: uniform, low: -2.0, high: 3.0, transform: logit, init: 0.0}
    - {name: C_to_O, dist: uniform, low: 0.1, high: 2.0, transform: logit, init: 0.55}

  fastchem_grid_jax:
    grid_path: ../../FastChem/fastchem_grid_MH_CO_gas_AG26_log10.zarr.zip
    solver:
      mode: vmap  # vmap | scan
    bounds:
      mode: clip
    species_map:
      # Optional: map retrieval species names to CE-grid species labels
      # CO: C1O1

Notes:

* Interpolation uses log-space coordinates:
  ``log10(T)``, ``log10(P)``, ``M/H`` (dex), ``log10(C/O)``.
* Active chemistry outputs are inferred from the configured opacity species.
* If H\ :sup:`-` special opacity is enabled (bf/ff), required species must be
  present in the mapped CE-grid outputs:
  bf requires ``H-``; ff requires ``H`` and ``e-``.

After running a retrieval, you can plot the median vertical chemistry profile
in the experiment directory using ``bestfit_chem.py``:

.. code-block:: bash

  cd experiments/HD209_Barstow_2020_trans_setup
  python bestfit_chem.py --config retrieval_config.yaml

To plot only selected species, pass a comma-separated list:

.. code-block:: bash

  python bestfit_chem.py --config retrieval_config.yaml --species H2O,CO,CH4,H-,H,e-
