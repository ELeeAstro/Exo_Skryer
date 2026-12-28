******************
Radiative transfer
******************

The geometry is set with ``physics.rt_scheme``:

.. list-table::
   :header-rows: 1
   :widths: 25 75

   * - ``rt_scheme``
     - Geometry
   * - ``transit_1d``
     - transmission, one column
   * - ``transit_1_5d``
     - transmission, independent evening and morning columns
   * - ``transit_1_5d_map``
     - transmission, one column per limb from a horizontal temperature map
   * - ``transit_2d``
     - transmission, day to night columns along the ray for each limb
   * - ``transit_3d``
     - transmission, as ``transit_2d`` with several latitudes per limb
   * - ``emission_1d``
     - emission, one column
   * - ``emission_1_5d``
     - emission, two columns mixed by area
   * - ``albedo_1d``
     - reflected light, not available yet

See :doc:`RT_trans` and :doc:`RT_em` for the methods, and :doc:`yaml_configuration` for all options.

Partial cloud cover
-------------------

With the parameter ``f_cloud`` the spectrum is the sum of a cloudy and a clear part of the same column:

.. math::

   F = f_{\rm cloud} F_{\rm cloudy} + (1 - f_{\rm cloud}) F_{\rm clear}

In transmission it is available for ``transit_1d``, ``transit_1_5d`` and ``transit_1_5d_map``. In emission use it
with ``rt_precision: float64``.

Precision
---------

``physics.rt_precision`` is ``float32`` or ``float64``. ``float64`` is recommended for both. Transmission uses
``float32`` by default and emission ``float64``. In emission ``float32`` is available for ``eaa``, ``dda`` and
``sh4``. The hydrostatic equilibrium, ray geometry, chemistry and likelihood are always in ``float64``.
