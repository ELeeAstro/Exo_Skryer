.. _gettingstarted:

***************
Getting started
***************

Install the code first, see :doc:`install`. The commands below are for an activated environment (``pixi shell``).

Opacity data
------------

Download the tables you need from the `opacity collection
<https://drive.google.com/drive/folders/1qmTAwizPOZATYvrOeXSDHTKKhxpi-LKA?usp=drive_link>`__ into ``opac_data/``. It has
correlated-k, opacity sampling and CIA tables, and FastChem grids. Do not unpack the ``.zarr.zip`` files.

- To make your own tables see :doc:`dace_tools`.
- Tables of TauREx (opacity sampling) and petitRADTRANS (correlated-k) from `ExoMol <https://www.exomol.com/>`__ can
  also be used.

Forward model
-------------

Calculate one spectrum first, to check the opacity paths and the setup. For transmission:

.. code-block:: bash

   cd experiments/forward_model_trans
   python run_forward_model.py --config forward_config.yaml
   python plot_spectrum.py --spectrum forward_spectrum_highres.txt

Check that the paths in ``forward_config.yaml`` exist. They are relative to the YAML file:

.. code-block:: yaml

   opac:
     wl_master: ../../opac_data/ck/wl_ck_R250.txt

     line:
       - {species: H2O, path: ../../opac_data/ck/H2O_ck_R250.zarr.zip}

     cia:
       - {species: H2-H2, path: ../../opac_data/cia/H2-H2_2011.zarr.zip}

With ``--obs`` the spectrum is also given in the bins of a data file:

.. code-block:: bash

   python run_forward_model.py --config forward_config.yaml --obs ../../obs_data/WASP-107b_JWST.txt

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Output
     - Columns
   * - ``forward_spectrum_highres.txt``
     - wavelength [um], transit depth
   * - ``forward_spectrum_binned.txt``
     - wavelength [um], half width of the bin [um], transit depth

``experiments/forward_model_em`` is the same for the emission of a brown dwarf, with the flux in erg s\ :sup:`-1`
cm\ :sup:`-2` cm\ :sup:`-1`.

First retrieval
---------------

The example is a retrieval of HD 209458b with the setup of Barstow (2020):

.. code-block:: bash

   cd experiments/HD209_Barstow_2020_trans_setup
   python -u -m exo_skryer.run_retrieval --config retrieval_config.yaml

The sampler is ``dynesty``, set with ``sampling.engine``. The output is written next to ``retrieval_config.yaml``:

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Output
     - Content
   * - ``posterior.nc``
     - posterior samples and the log-likelihood of each sample (ArviZ)
   * - ``evidence.json``
     - evidence and its error, effective sample size, largest and median log-likelihood
   * - checkpoint files
     - state of the sampler, to continue a run. The name depends on the sampler

To keep several setups in one folder call them ``retrieval_<name>.yaml``. Each one writes to its own folder ``<name>/``.

.. warning::

   A run with ``resume: true`` continues from the checkpoint in the output folder, also if the YAML file has changed.
   Use a new name for a new setup.

Read the results in Python with:

.. code-block:: python

   import arviz as az

   idata = az.from_netcdf("posterior.nc")
   log_like = idata.sample_stats["log_likelihood"].values   # (chains, draws)
   best = idata.attrs["max_log_likelihood"]

Parameters with ``marginalise: true`` are drawn again after sampling, so they are in the posterior as well.

Plots
-----

.. code-block:: bash

   python posterior_corner.py --config retrieval_config.yaml --label-map corner_config.yaml   # corner plot
   python bestfit_plot.py --config retrieval_config.yaml                                      # spectrum
   python T_p_plot.py --config retrieval_config.yaml                                          # T-p profile
   python bestfit_chem.py --config retrieval_config.yaml --species H2O,CO,CH4                 # VMRs

See :doc:`postprocessing` for the other scripts.

Chemical equilibrium
--------------------

To retrieve [M/H] and C/O instead of the abundance of each species, change the chemistry scheme and replace the
``log_10_f_<species>`` parameters. Chemulator needs no other files:

.. code-block:: yaml

   physics:
     vert_chem: chemulator

   params:
     - { name: M_to_H, dist: uniform, low: -2.0, high: 2.5, transform: logit, init: 0.0 }
     - { name: C_to_O, dist: uniform, low: 0.0631, high: 1.995, transform: logit, init: 0.55 }

The other equilibrium schemes are in :doc:`vert_chem`.

Next steps
----------

- :doc:`preparing_obs_data` for your own data
- :doc:`yaml_configuration` for all options
- :doc:`samplers` to choose a sampler
- the `web app <https://exoskryer.streamlit.app/>`__ makes a first YAML file
