****************
Opacity sampling
****************

Line opacities are cross sections [cm\ :sup:`2` molecule\ :sup:`-1`] on a high resolution wavelength grid:

.. math::

   \kappa = \sum_{s} \frac{X_{s} \, \sigma_{s}(\lambda, T, p)}{\overline{\mu} \, {\rm amu}}

.. code-block:: yaml

   physics:
     opac_line: os

   opac:
     wl_master: ../../opac_data/os/wl_R20000.txt
     ck: False
     line:
       - {species: H2O, path: ../../opac_data/os/H2O_R20000.zarr.zip}

- All tables must be on the grid of ``wl_master``.
- Interpolation is linear in log p, and PCHIP in log T (``opac.T_interp``).
- Tables are read from ``.zarr.zip``, ``.zarr`` and ``.npz``. See :doc:`dace_tools` to make them.
- The species name is taken from the table.
