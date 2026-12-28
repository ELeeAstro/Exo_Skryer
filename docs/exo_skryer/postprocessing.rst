***************
Post-processing
***************

Output files
------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - File
     - Content
   * - ``posterior.nc``
     - posterior samples in ArviZ format, with the log-likelihood of each sample in ``sample_stats``
   * - ``evidence.json``
     - evidence and its error, effective sample size, largest and median log-likelihood
   * - others
     - checkpoint and output files of the sampler

.. code-block:: python

   import arviz as az

   idata = az.from_netcdf("posterior.nc")
   log_like = idata.sample_stats["log_likelihood"].values   # (chains, draws)
   best = idata.attrs["max_log_likelihood"]

- Parameters integrated out of the likelihood (``marginalise: true``) are drawn again for each sample, so they are in
  the posterior as well.
- ``logZ``, ``logZ_err`` and ``ESS`` are also attributes of ``posterior.nc``. NUTS has no evidence, and gives the
  smallest bulk and tail effective sample size.

Plotting scripts
----------------

The setups in ``experiments/`` have their own plotting scripts. They all take ``--config`` and read from the output
folder of that config.

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - Script
     - Plot
   * - ``posterior_corner.py``
     - corner plot. ``--label-map corner_config.yaml`` sets the labels and order, ``--kde-diag`` gives smooth histograms
   * - ``posterior_nautilus.py``
     - all nautilus samples
   * - ``bestfit_plot.py``
     - transmission spectrum with the data
   * - ``bestfit_em_plot.py``
     - emission spectrum with the data
   * - ``T_p_plot.py``
     - T-p profile
   * - ``bestfit_chem.py``
     - VMR profiles. ``--species H2O,CO`` chooses the species

Set ``opac.full_grid: True`` to plot the spectrum at all wavelengths of the opacity tables.
