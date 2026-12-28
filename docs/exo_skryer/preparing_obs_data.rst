**************************
Preparing observed spectra
**************************

The data file is a text file with one row per spectral bin. Lines that start with ``#`` are comments.

.. list-table::
   :header-rows: 1
   :widths: 18 82

   * - Column
     - Content
   * - ``wl``
     - centre of the bin [um]
   * - ``dwl``
     - **half** width of the bin [um]
   * - ``y``
     - :math:`(R_{\rm p}/R_{\rm s})^{2}` for transmission, flux ratio or flux
       [erg s\ :sup:`-1` cm\ :sup:`-2` cm\ :sup:`-1`] for emission
   * - ``dy``
     - 1 sigma error of ``y``
   * - ``dy_lower``
     - optional, lower error. The larger of the two is used
   * - response
     - optional, see below. ``boxcar`` if not given
   * - offset group
     - optional, name of the instrument. Bins with the same name share the parameter ``offset_<group>`` [ppm]

.. code-block:: text

   # wl    dwl     depth     dy       response  group
   5.064   0.075   0.020065  0.000084 boxcar    MIRI
   5.214   0.075   0.020083  0.000091 boxcar    MIRI

The path is relative to the YAML file:

.. code-block:: yaml

   data:
     obs: ../../obs_data/my_planet.txt

Response functions
------------------

The model spectrum is averaged over each bin with a response function:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - Name
     - Response
   * - ``boxcar``
     - uniform between ``wl - dwl`` and ``wl + dwl``
   * - ``gauss:<f>``
     - Gaussian with a FWHM of ``f`` pixels, one pixel is ``2 dwl``. E.g. ``gauss:2.2`` for JWST NIRSpec PRISM
   * - ``gauss_R:<R>``
     - Gaussian with a FWHM of :math:`\lambda / R`
   * - ``S36``, ``S45``, ``MIRI_4A``
     - photon weighted filter curve from ``telescope_data/``

- Use a Gaussian when the spectrum is sampled more finely than its resolution.
- Gaussians extend to 4 sigma on both sides of the centre. The model needs several wavelengths per sigma, there is a
  warning if it has fewer than 3.
- With correlated-k tables the model only covers the bins, so the wings are cut at the ends of the data and at gaps.

Limb spectra
------------

``transit_1_5d`` uses two files, ``data.obs_east`` (evening) and ``data.obs_west`` (morning), as half-annulus depths
:math:`0.5 (R_{\rm limb}/R_{\rm s})^{2}`. A measured covariance of the two can be given with ``data.obs_cov``.
