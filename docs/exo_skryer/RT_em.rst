***************************
Emission radiative transfer
***************************

The emission solvers include thermal emission and multiple scattering in plane-parallel layers. The solver is set with
``physics.em_scheme``:

.. list-table::
   :header-rows: 1
   :widths: 22 48 30

   * - ``em_scheme``
     - Method
     - Use
   * - ``eaa``
     - extended absorption approximation
     - default, for weak or no scattering
   * - ``toon89``
     - two-stream with source function, Toon et al. (1989)
     - comparison with other codes
   * - ``dda``
     - four-stream discrete ordinates, adding method
     - recommended, also for scattering clouds
   * - ``sh4``
     - four-stream spherical harmonics, Rooney et al. (2024)
     - scattering clouds
   * - ``adding_doubling``
     - adding-doubling with 8 streams
     - reference, slowest

Planets and brown dwarfs
------------------------

With ``emission_mode: planet`` the spectrum is the planet to star flux ratio

.. math::

   \frac{F_{\rm p}}{F_{\rm s}} \left(\frac{R_{\rm p}}{R_{\rm s}}\right)^{2}

with the stellar flux from ``data.stellar``, or the parameter ``F_star``. With ``emission_mode: brown_dwarf`` it is the
flux at the distance ``D`` [pc]:

.. math::

   F \left(\frac{R_{\rm p}}{D}\right)^{2}

Lower boundary
--------------

The bottom of the grid reflects the radiation from above and emits the internal flux, so the net flux is
:math:`\pi B_{\lambda}(T_{\rm int})`. It is zero if ``T_int`` is not a parameter. If the spectrum depends on this
boundary the grid is too shallow: increase ``p_bot``, 1000 bar is typical.

Two columns
-----------

``emission_1_5d`` mixes two independent columns, e.g. a hot and cold region or a patchy brown dwarf:

.. math::

   F = f_{\rm area} F_{\rm c1} + (1 - f_{\rm area}) F_{\rm c2}

Parameter names end in ``_joint``, ``_c1`` or ``_c2``, and ``f_area_joint`` is required. Use a prior of one sign for an
offset such as ``delta_T_int_c2``, so that the columns cannot swap.
