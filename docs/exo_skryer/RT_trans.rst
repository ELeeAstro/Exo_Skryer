*******************************
Transmission radiative transfer
*******************************

The transit depth is the opaque disc below the model plus the annuli of all rays:

.. math::

   \delta = \frac{1}{R_{\rm s}^{2}}\left[R_{\rm bot}^{2} + \sum_{i} 2 b_{i} \Delta b_{i}
   \left(1 - e^{-\tau_{i}}\right)\right]

with impact parameters :math:`b_{i}` at the layer midpoints. The slant optical depth is

.. math::

   \tau_{i} = \sum_{l} P_{il} \, \kappa_{l} \rho_{l} \Delta z_{l}

where :math:`P_{il}` is the path length of ray :math:`i` in layer :math:`l` divided by the layer thickness.

Scattering is treated as extinction. Refraction is not available yet.

Several columns
---------------

The 1.5D to 3D geometries use the ray paths of TRIDENT (MacDonald & Lewis 2022). Each column is a 1D atmosphere in
hydrostatic equilibrium. The columns share the radius ``R_p`` at ``p_ref`` and the rays are on one grid for all columns.
A ray that goes below the bottom of a column is opaque.

- ``transit_1_5d``: evening (east) and morning (west) columns, with their own parameters. The limb spectra are
  half-annulus depths, :math:`0.5 (R_{\rm limb}/R_{\rm s})^{2}`.
- ``transit_1_5d_map``, ``transit_2d`` and ``transit_3d``: the temperature of each column is from a horizontal map,
  see ``physics.T_field`` in :doc:`yaml_configuration`.

Parameters
----------

- ``R_s`` [R\ :sub:`sun`]: stellar radius
- ``R_p`` [R\ :sub:`jup`]: planet radius at the reference pressure
- ``log_10_g``: gravity at ``R_p`` [cm s\ :sup:`-2`], or ``M_p`` [M\ :sub:`jup`] in 1D
- ``f_cloud``: cloud fraction, optional
