**********************
Correlated-k opacities
**********************

Correlated-k tables give the opacity distribution in each wavelength bin at the points of a quadrature in g.

.. code-block:: yaml

   physics:
     opac_line: ck

   opac:
     wl_master: ../../opac_data/ck/wl_ck_R250.txt
     ck: True
     ck_mix: RORR
     line:
       - {species: H2O, path: ../../opac_data/ck/H2O_ck_R250.zarr.zip}

- ``opac.ck`` must be ``True`` for ``opac_line: ck``.
- All tables must have the same wavelengths and g points.
- Species are mixed with ``opac.ck_mix``: :doc:`ck_mix_RORR`, :doc:`ck_mix_PRAS` or :doc:`ck_mix_TRANS`.
  ``TRANS`` is recommended for transmission. Emission needs ``RORR`` or ``PRAS``.
- Interpolation is linear in log p, and PCHIP in log T (``opac.T_interp``).
- Tables are read from ``.zarr.zip``, ``.zarr``, ``.h5``, ``.hdf5`` and ``.npz``. See :doc:`dace_tools` to make them.
- The resolution of the tables should be well above that of the data.
