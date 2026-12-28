.. _dace_tools:

*************************
Opacity tables from DACE
*************************

The scripts in ``opac_data/DACE_tools/`` convert cross sections of the `DACE opacity database
<https://dace.unige.ch/opacityDatabase/>`__ into tables for Exo Skryer:

- ``Gen_os_table_R_zarr.py``: opacity sampling
- ``Gen_ck_table_R_zarr.py``: correlated-k, with 16 Gauss-Legendre points, 8 on each side of g = 0.9

Both write zarr tables on a wavelength grid with constant resolution R.

Running
-------

1. Download the ``.bin`` files of a species from DACE and unpack them in a folder, e.g.
``opac_data/opacities/H2O_EXOMOL/``.
2. Set the wavelength range, resolution and species in ``input_os.txt`` or ``input_ck.txt``.
3. Run the script and move the tables:

.. code-block:: bash

   cd opac_data/DACE_tools
   python Gen_ck_table_R_zarr.py --input input_ck.txt
   mv H2O_ck_R250.zarr.zip wl_ck_R250.txt ../ck/

Opacity sampling tables go to ``opac_data/os/``. Always use the ``.zarr.zip`` file in the YAML file.

Input file
----------

.. code-block:: text

   # wl start (micron)
   0.3
   # wl end (micron)
   30.0
   # resolution (R = λ/Δλ)
   250
   # wavelength output file
   wl_ck_R250.txt
   # output base name template (.zarr and .zarr.zip will be produced)
   H2O_ck_R250.txt
   # input form (currently unused, set to 1)
   1
   # species  mol_weight  T_min  T_max  wn_start  wn_end  binary_dir
   H2O 18.01528 50 6100 0 42000 ../opacities/H2O_EXOMOL
   CO  28.0101  50 6100 0 23000 ../opacities/CO_EXOMOL

- The first 14 lines are the header. The species follow, one per line, up to the first blank line. Lines with ``#`` are
  skipped. The templates have the molecular weight and wavenumber range of many species.
- ``mol_weight`` is in g mol\ :sup:`-1`, temperatures in K and wavenumbers in cm\ :sup:`-1`.
- ``T_min`` and ``T_max`` are not used, the temperatures are from the files in the folder.
- With more than one species the output is named ``<species>_R<R>`` or ``<species>_ck_R<R>``.
- Typical resolutions are 10000 to 20000 for opacity sampling and 250 to 1000 for correlated-k.

DACE files
----------

One file per temperature and pressure, with a wavenumber step of 0.01 cm\ :sup:`-1`, in single precision:

.. list-table::
   :header-rows: 1
   :widths: 25 45 30

   * - Species
     - File name
     - Unit
   * - most
     - ``Out_<wn_start>_<wn_end>_<T>_<P>.bin``
     - cm\ :sup:`2` g\ :sup:`-1`
   * - Fe, FeII
     - ``<T>_<P>.bin``
     - cm\ :sup:`2` molecule\ :sup:`-1`

The tables are in cm\ :sup:`2` molecule\ :sup:`-1`, the scripts convert with ``mol_weight``. There are 34 pressures
between 1e-8 and 1e3 bar.

Tables
------

.. list-table::
   :header-rows: 1
   :widths: 22 40 38

   * - Dataset
     - Shape
     - Content
   * - ``temperature``
     - (nT)
     - temperature [K]
   * - ``pressure``
     - (nP)
     - pressure [bar]
   * - ``wavelength``
     - (nwl)
     - wavelength [um], ascending
   * - ``g_points``, ``g_weights``
     - (ng), correlated-k only
     - quadrature points and weights
   * - ``cross_section``
     - (nT, nP, nwl) or (nT, nP, nwl, ng)
     - log10 of the cross section [cm\ :sup:`2` molecule\ :sup:`-1`], at least -99
   * - attribute ``molecule``
     -
     - name of the species

In the YAML file
----------------

.. code-block:: yaml

   physics:
     opac_line: ck

   opac:
     wl_master: ../../opac_data/ck/wl_ck_R250.txt
     ck: true
     ck_mix: RORR

     line:
       - {species: H2O, path: ../../opac_data/ck/H2O_ck_R250.zarr.zip}
       - {species: CO,  path: ../../opac_data/ck/CO_ck_R250.zarr.zip}

For opacity sampling use ``opac_line: os`` and ``ck: false``. ``wl_master`` must be the wavelength file written with the
tables, and all tables must have the same resolution.
